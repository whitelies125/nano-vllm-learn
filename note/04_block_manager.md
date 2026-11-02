
### Block

block 的定义为：

```python
class Block:
    def __init__(self, block_id):
        self.block_id = block_id # id
        self.ref_count = 0 # 可被多个消费者共享使用
        self.hash = -1 # 由 {本块对应的一段 token_ids 和前一块的 hash} 计算得来
        self.token_ids = [] # 本块对应的一段 token_ids 序列
```


### BlockManager

BlockManager 用来管理 block，定义为：kk

```python
class BlockManager:
    def __init__(self, num_blocks: int, block_size: int):
        # 单个 block 的大小，单位是多少个 token
        self.block_size = block_size
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        self.hash_to_block_id: dict[int, int] = dict()
        # 未使用的 block_id
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        # 被使用中的 block_id
        self.used_block_ids: set[int] = set()
```

这里 BlockManager 将 block 划分为了 free_block（ref_count = 0） 和 used_block（ref_count > 0）。

BlockManager 提供了一些功能，比如申请、释放 block：

```python
    # check 当前 block 使用情况是否可满足该 seq. 此函数不进行分配或修改
    #
    # 目的是计算 seq 所需的 free_block 数，这里称为 new_block 数，再和 free_block 数比较大小
    # 从头依次查找是否有可复用(cache 命中)的连续前缀缓存
    # cache 命中 used_block 时，因可共享使用，不消耗 free_block，故不计入 new_block 数；
    # cache 命中 free_block 时，需要占用 free_block，计入 new_block 数。
    # cache 未命中时，停止。

    # 返回：
    #     -1：new_block > free_block 数量，说明 free_block 不足
    #     >= 0：返回 cache 命中了的可复用的前缀缓存块数量。
    def can_allocate(self, seq: Sequence) -> int:

    # 申请 block
    ## 1. 申请 cache 命中的 block
    ###  如果申请的 block 是 used_block，则 ref_count += 1
    ###  如果申请的 block 是 free_block，则 ref_count = 1，移动至 used_block 中
    ## 2. 申请后面 cache 未命中的 block
    ### 显然就是从 free_block 里申请了，清空 block 信息，移动至 used_block 中
    def allocate(self, seq: Sequence, num_cached_blocks: int):

    # 释放 seq 使用的 block
    ## block 的 ref_count -= 1，若减后为 0 则移动至 free_block 中
    ## 注意，释放 block 只是减少了 ref_count，并没有清空 block 信息，这样留给申请时说不定 cache 命中了
    ## 清空 seq.block_table
    def deallocate(self, seq: Sequence):
    
    # check 是否有足够的 block 可以写入. 此函数不进行分配或修改
    # 因为 seq 追加写入生成的 token 后可能需要新的 block
    def can_append(self, seq: Sequence) -> bool:

    # 根据情况申请新 block.
    # 新生成的 token 超出 block 容量时，申请新 block
    def may_append(self, seq: Sequence):
```

2026.11.12