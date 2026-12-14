我对 PagedAttention 的理解，大致可简单概括为：内存池+分页管理+智能指针（引用计数）+双向链表。

### 要解决的问题

存储一长串 Token 序列的 KV Cache 需要很大的显存

PagedAttention 之前采用的显存管理方式相当朴素，直接分配一整块连续的显存供使用。
这种方式过于朴素，自然也与初学《操作系统》中内存管理一节中相同，会碰上内部碎片（分配的内存未充分利用）和外部碎片（已分配显存之间存在的零散空闲显存无法充分利用）的问题。

显存与内存一样，总是有限的，自然需要更高效地利用起来。

PagedAttention 的提效思路基本与《操作系统》中分页存储管理理念一致：物理内存划分为以页为单位的多个物理页；应用看到和操作的是连续的虚拟地址，由操作系统转换为物理地址。

《操作系统》的分页存储管理，我这里就不赘述了。

### 分页/分块管理
在 PagedAttention 中，对 KV Cache 的管理是类似的：

将显存进行分页/分块，最小单位为一个 KV Block，每个 KV Block 可以存储 N 个 Token 的 KV。
一个请求的 KV Cache 显存分配，在逻辑上是连续的，但在物理显存上可以是不连续的。
使用 Block Table 进行逻辑 block 到物理 block 的转换。
#### 地址转换

以 nano-vllm 为例：

```python
	seq.block_table = [7,2,11]
```
则表明这个 Sequence 使用 3 个逻辑块，对应的物理块是 7，2，11。

```python
	# decode 阶段计算出要处理的 token 的物理显存位置
	slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1)
```

decode 阶段处理 token 的物理显存位置 = 物理块号 x 块大小 + 块内偏移（要处理的 Token 号）
#### 内部碎片

朴素的连续分配管理方式，需要分配足够长的显存，事实上会浪费更多显存空间未充分利用。
采用非连续分页管理方式，现在最多浪费一个 KV Block 内 N-1 个 Token 的显存大小未充分利用。

内部碎片浪费率下降。

#### 外部碎片

现在，允许了非连续的显存分配。
显存可以从多个已分配 Block 之间的空闲 Block 取得，组成连续的逻辑 Block 使用。

外部碎片浪费率下降。
### BlockManager

与通常的内存池思路一致，预先分配好一块显存，以 Block 为单位进行进行管理。

以 nano-vllm 为例，使用 BlockManager 对 Block 进行管理，其中主要的数据结构有：

```python
class BlockManager:
    def __init__(self, num_blocks: int, block_size: int):
        self.blocks # 保存 Block 的 list
        self.hash_to_block_id: # hash 映射到 block_id 的 map
        self.free_block_ids: # 无逻辑块使用的 block_id 的 deque(双向链表)
        self.used_block_ids: # 有逻辑块使用中的 block_id 的 set
```

逻辑也是比较简单。

#### 引用计数

在以 Block 为单位的显存管理机制的基础上，可以实现 Block 粒度的复用。

一个请求 Sequence 使用 M 块 Block。
考虑有多个 Seq 请求时，不同 Seq 的 Block 是有可能内容相同的。

自然的，只需要修改 Seq 的 Block Table，即可实现 Block 的复用。

例如，两个 Seq 的逻辑块和物理块可能是这样的，其中物理块 2，5，6 被复用：
```python
	seq_1.block_table = [7,2,9,5,6,12,15]
	seq_2.block_table = [9,2,3,5,6,13]
```

因此，对于一个物理块，还需要记录其被多少个逻辑块使用，仅当最后一个使用该物理块的逻辑块释放时，才是真正的释放。
这里的机制也就是引用计数。

关于如何判定两 Seq 的 Block 可共享（其实是计算 hash），这个后面讲 Prefix Cache 再说。
#### 申请

```python
    def allocate(self, seq: Sequence, num_cached_blocks: int):
		#...
	        # 计算出 hash
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            # 根据 hash 找到 block_id
            block_id = self.hash_to_block_id[h]
            block = self.blocks[block_id]
            if block_id in self.used_block_ids:
	            # 处理 used_block_ids 情况
                block.ref_count += 1
            else:
	            # 处理 free_block_ids 情况
                block.ref_count = 1
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            seq.block_table.append(block_id)
		# ...

```

一个逻辑块申请 Block 时，会先尝试计算出 hash 并在 hash_to_block_id 中进行匹配：
1. 如果 hash 未命中，则从 free_block_id 头出队一个 Block 使用，并移动至 used_block_id。
2. 如果 hash 命中，
   此时 Block 可能在 used_block_id 中，则直接引用计数+1；
   此时 Block 也可能在 free_block_ids 中，则直接取出到 used_block_id 使用。
   （这就是为什么数据结构要使用双向链表，因为会从中间删除元素）
#### 释放

```python
    def deallocate(self, seq: Sequence):
        for block_id in reversed(seq.block_table): # 逆序遍历
            block = self.blocks[block_id]
            block.ref_count -= 1 # 引用计数 - 1
            if block.ref_count == 0: # 引用计数为 0 时，才真正释放
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()
```

一个逻辑块释放时，此时 Block在 used_block_id 中，首先引用计数 -1。如果引用计数 -1 后为 0，则移动到 free_block_id。

注意的是，释放 block 并不会 memset 置零其中的数据，这是为了方便万一申请时 cache 命中了，还能直接复用。
##### 逆序释放

上述 nano-vllm 示例代码中，可以注意到，在释放逻辑块时，是以逆序的方式进行释放：

这种逆序释放的顺序， 会使得 Seq 的 Block 逆序接入空闲块链表中。

例如：
```python
	# 释放前
	free_block_ids = [];
	seq.block_table = [1,2,3]
	# 释放后
	free_block_ids = [3,2,1]
	seq.block_table = []
```

这是因为，Block 使用 Hash 来计算是否缓存命中，而 Hash 的计算方式依赖自身以及排序在前的一个 Block 的信息。
递归定义下，也就是 Block 的 Hash 依赖自身以及排序在该 Block 之前的所有 Block 的信息。

因此，一个 Seq 的 Block 中，排序越往前的 Block，其缓存命中可复用的可能性越高；排序越往后的 Block，缓存命中的可能性越低。=
毕竟越往后，内容越多，内容完全一致的可能性更低了。

所以，将排序靠前的 Block 释放时放在 free_block_ids 的末尾，使缓存命中可能性低的 Block 先从链表头取出被覆写，可以延长缓存可能性高的 Block 被命中的时间窗口。
