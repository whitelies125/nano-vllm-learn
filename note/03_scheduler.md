schduler 被调用的地方有：

```python
class LLMEngine:
    def __init__(self, model, **kwargs):
        self.scheduler = Scheduler(config)
        
    def add_request(self, prompt: str | list[int], 
        self.scheduler.add(seq)
    def step(self):
        seqs, is_prefill = self.scheduler.schedule()
        self.scheduler.postprocess(seqs, token_ids, is_prefill)

    def is_finished(self):
        return self.scheduler.is_finished()
```
### \_\_init\_\_

初始化函数，比较简单。

```python
    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        # 保存 waiting 状态 seq 的队列
        self.waiting: deque[Sequence] = deque()
        # 保存 running 状态 seq 的队列
        self.running: deque[Sequence] = deque()
```

其它可以暂时忽略。
这里知道有两个队列来管理 seq。
#### add

```python
    def add(self, seq: Sequence):
        self.waiting.append(seq)
```

也是很简单的函数，把 seq 加入 waiting 队列。
### is_finished

```python
    def is_finished(self):
        return not self.waiting and not self.running
```

两个队列都为空，那不就说明没东西调度了嘛，返回 true。
### Scheduler

写到这里的时候，我意识到逐行给代码写笔记的形式，实在是太古法和低效了。
应该是从代码中提取出上层的逻辑模型，才是更合理、高效的阅读方式。

2026.10.30