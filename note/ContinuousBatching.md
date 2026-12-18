每完成一次迭代后，就重新计算一次调度。
#### Scheduler

首先要弄明白的是，nano-vllm 中的调度 scheduler 是干什么的。
#### waiting/running 队列

scheduler 是用来管理请求 Seq 的，主要的数据结构为：
```python
class Scheduler:
    def __init__(self, config: Config):
	    #...
	    # waiting 队列，等待进行 prefill 的 seq
        self.waiting: deque[Sequence] = deque()
        # running 队列，等待进行 decode 的 seq
        self.running: deque[Sequence] = deque()
```

省略掉其它成员，主要就两个队列：
- waiting 队列：存放还需要进行 prefill 的 seq。
- running 队列：已完成 prefill，存放可进行 decode 的 seq。

同时也可对应上 Sequence 的状态：

```python
class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()
```

更详细一点的说，处于 waiting 队列中的 seq 来源有：
- 新请求：刚加入调度器 scheduler，还未进行过 prefill
- 进行部分 prefill 的请求：已经 prefill 分块处理了一部分 token，还需继续完成 prefill 阶段
- 被抢占的请求：之前已完成 prefill，但是因为 KV cache 不足，该 seq 的 block 被抢占，因此需要重新进行 prefill。

处于 running 队列中的 seq 来源有：
- 本轮调度后即完成 prefill 的请求：虽然还需 prefill 处理，但本轮调度选中且本轮调度后即完成 prefill 阶段的请求。
- 已经完成 prefill 处于 decode 阶段的请求：已完成 prefill 阶段进入 decode 阶段的请求。
#### schedule()

在 nano-vllm 中，scheduler 主要函数为 schedule，它负责返回本次调度选中的要处理的 Seq 们。

代码逻辑可以简述为：
1. 若 waiting 队列非空，则从 waiting 队列中选出 seq 并返回；
2. 若 running 队列非空，则从 running 队列中选出 seq 并返回；

所以逻辑就是：
- 优先只返回进行 prefill 的 seq，如果没有，那就返回进行 decode 的 seq。
- 返回的 seq 只会是都进行 prefill 的；或者都进行 decode 的。

简化的代码如下：

```python
    def schedule(self) -> tuple[list[Sequence], bool]:
        scheduled_seqs = [] # 保存本次调度要处理的 seq

        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            # 从 waiting 队列中...
            # 选出要处理 prefill 的 seq 加入返回列表
            scheduled_seqs.append(seq)
        if scheduled_seqs:
            return scheduled_seqs, True

        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            # 从 running 队列中...
            # 选出要处理 decode 的 seq 加入返回列表
            scheduled_seqs.append(seq)
        return scheduled_seqs, False
```

#### Continuous Batching 迭代级调度

这个概念是指：每完成一次迭代后，就重新计算一次调度。
与之相对的概念是：Static Batching 静态批处理。

