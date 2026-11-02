from collections import deque
import xxhash
import numpy as np

from nanovllm.engine.sequence import Sequence


class Block:

    def __init__(self, block_id):
        self.block_id = block_id # id
        self.ref_count = 0 # 可被多个消费者共享使用
        self.hash = -1 # 由 {本块对应的一段 token_ids 和前一块的 hash} 计算得来
        self.token_ids = [] # 本块对应的一段 token_ids 序列

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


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

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    def _allocate_block(self) -> int:
        block_id = self.free_block_ids.popleft()
        block = self.blocks[block_id]
        assert block.ref_count == 0
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]
        block.reset()
        self.used_block_ids.add(block_id)
        return block_id

    def _deallocate_block(self, block_id: int):
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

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
        h = -1
        num_cached_blocks = 0 # cache 命中的 block 数
        num_new_blocks = seq.num_blocks # 处理 seq token 序列 需要的 block 数（向上取整）
        for i in range(seq.num_blocks - 1):
            token_ids = seq.block(i) # 取出第 i 块 block 对应的 token 序列
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id.get(h, -1)
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                break # cache 未命中
            num_cached_blocks += 1
            if block_id in self.used_block_ids: # block id 正在被使用
                num_new_blocks -= 1 # 可共享使用，因此所需 block 数 -1
        if len(self.free_block_ids) < num_new_blocks:
            return -1 # free block 数不足，返回 -1
        return num_cached_blocks # 否则，返回 cache 命中的 block 数

    # 申请 block，申请到的 block id 信息放在 seq.block_table 中
    ## 1. 申请 cache 命中的 block
    ###  如果申请的 block 是 used_block，则 ref_count += 1
    ###  如果申请的 block 是 free_block，则 ref_count = 1，移动至 used_block 中
    ## 2. 申请后面 cache 未命中的 block
    ### 显然就是从 free_block 里申请了，清空 block 信息，移动至 used_block 中
    def allocate(self, seq: Sequence, num_cached_blocks: int):
        assert not seq.block_table
        h = -1
        # 处理 cache 命中的 block 申请
        for i in range(num_cached_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id[h]
            block = self.blocks[block_id]
            if block_id in self.used_block_ids:
                block.ref_count += 1
            else:
                block.ref_count = 1
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            seq.block_table.append(block_id)
        # 处理 cache 未命中的 block 申请
        for i in range(num_cached_blocks, seq.num_blocks):
            seq.block_table.append(self._allocate_block())
        seq.num_cached_tokens = num_cached_blocks * self.block_size

    # 释放 seq 使用的 block
    ## block 的 ref_count -= 1，若减后为 0 则移动至 free_block 中
    ## 注意，释放 block 只是减少了 ref_count，并没有清空 block 信息，这样留给申请时说不定 cache 命中了
    ## 清空 seq.block_table
    def deallocate(self, seq: Sequence):
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    # check 是否有足够的 block 可以写入. 此函数不进行分配或修改
    # 因为 seq 追加写入生成的 token 后可能需要新的 block
    def can_append(self, seq: Sequence) -> bool:
        # Sequence 实现了 __len__ 所以这里 len(seq) 返回的是 seq.num_tokens
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    # 根据情况申请新 block.
    # 新生成的 token 超出 block 容量时，申请新 block
    def may_append(self, seq: Sequence):
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self._allocate_block())

    def hash_blocks(self, seq: Sequence):
        start = seq.num_cached_tokens // self.block_size
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        if start == end: return
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1
        for i in range(start, end):
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block.block_id
