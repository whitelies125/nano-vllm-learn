
上一节说到 nano-vllm 使用 paged attention 对现存进行分块管理。
基于分块管理的机制，可以用引用计数的方式实现 Block 的复用。
这一节简单描述如何判定可复用。
#### 问题场景

因为 token 的 K、V 计算只依赖它自身及其它前面的 token 序列。
在前面 token 序列一致的情况下，其 K、V 都是一致的。

而在多轮对话、或带有相同提示词的不同对话中，经常出现这样的场景：最前的 token 序列很多是一致的。

因此没有必要每次把前面重复的 token 的 K、V 重算一边。
#### paged attention 提供的基础

paged attention 提供了以下基础：
1. KV cache 以 Block 为最小单位进行存储
2. KV cache 以 Block Table 从逻辑块到物理块映射。
3. 使用引用计数，记录物理块被多少个逻辑块使用。
4. 最后一个未写满的逻辑块不参与 Block 复用。避免了写冲突的问题。

prefix cache 侧重于时间局部性原理，一个 Block 当前被使用，则它很可能在未来也被使用。也就是使未来的请求 Seq 复用。
#### Block

在 nano-vllm 中，Block 的数据结构有以下定义：

```python
class Block:
    def __init__(self, block_id):
        self.block_id = block_id # id
        self.ref_count = 0 # 引用计数
        self.hash = -1 # hash 值
        self.token_ids = [] # 存储 token id 序列
```

其中，hash 值用来判断是否 cache 命中。
#### hash 计算方式

Block 的 hash 输入为 3 个参数：
- 前一个逻辑块的 hash
- 自身保存的 token id 序列

对应 nano-vllm 中计算 hash 的函数为：
```python
    # token_ids：本 Block 存储的 token id 序列
    # prefix：前一个 Block 的 hash
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        if prefix != -1: # -1 表示为首个 block，没有 prefix 参与计算
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()
```

#### 尝试复用时连续查找

可见，每个 Block 的 hash 计算都依赖前一个 Block 的 hash，这是个递归定义。
因此，如果一个 Block 的 cache 命中，则说明，在此之前的所有 Block 都是可复用的。

实际上，prefix cache 复用的也是开头连续的 Block 序列。

在 nano-vllm 中计算可复用的 block 时：

```python
    def can_allocate(self, seq: Sequence) -> int:
        h = -1
        num_cached_blocks = 0 # cache 命中的 block 数
        #...
        # for 循环从 seq 的第一个 block 开始寻找连续 hash 命中的 block
        for i in range(seq.num_blocks - 1):
            # 取出第 i 块 block 存储的 token id 序列
            token_ids = seq.block(i)
            # 传入 token id 序列 和 前一block 的hash 值，计算 hash
            h = self.compute_hash(token_ids, h)
            # 在 hash_to_block_id 中查询到 block_id
            block_id = self.hash_to_block_id.get(h, -1)
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                break # 一旦 cache 未命中，说明连续可复用 block 序列到最大长度了，break;
            num_cached_blocks += 1 # cache 命中，可复用的连续 block 数 +1
        #...
        return num_cached_blocks
```

例如，Seq A 的 block 1，2，3，4，Seq B 命中了 block 1，2；则可直接复用省去对 block 1，2 的 prefill。

#### 未写满的 block 不计算hash，也不加入映射表

在 nano-vllm 中，hash_blocks 函数在 scheduler.postprocess 阶段负责为写满的 block 更新 hash：

```python
    def hash_blocks(self, seq: Sequence):
	    # start 是从 cache 未命中的逻辑块开始
        start = seq.num_cached_tokens // self.block_size
        # end 是到最后一个写满的逻辑块结束
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        if start == end: return
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1
        # 依旧是连续处理
        for i in range(start, end):
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block.update(h, token_ids)
            # 加入 cache 映射表
            self.hash_to_block_id[h] = block.block_id
```

可以计算发现，最后一块 block 未写满，end 是不涵盖的。
这也就意味着，写满的 block 是提供只读共享，未写满的 block 不参与，同时也避免了写冲突。

2026.12.15