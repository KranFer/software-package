from task.task_record import TaskRecord
from random import uniform
import matplotlib.pyplot as plt
import numpy as np

class RealTimeVisualizer:
    STATUS_COLORS = {
        "pending": "red",
        "assigned": "blue",
        "in_progress": "yellow",
        "completed": "gray",
        "timeout": "black"
    }

    def __init__(self, agents, tasks, MAPAREA_x1, MAPAREA_x2, MAPAREA_y1, MAPAREA_y2):
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(10, 10))
        self.running = True
        self.fig.canvas.mpl_connect('close_event', self._on_close)

        self.agents = agents
        self.task_buffer = tasks.copy()  # внутренний буфер задач

        # scatter для агентов
        agent_colors = ["red" if getattr(a, "is_malicious", False) else "green" for a in agents]
        self.agent_scatter = self.ax.scatter(
            [a.pos[0] for a in agents],
            [a.pos[1] for a in agents],
            c=agent_colors, s=200, edgecolors="k", zorder=3
        )

        # scatter для задач из буфера
        task_colors = [self.STATUS_COLORS.get(t.status, "red") for t in self.task_buffer]
        self.task_scatter = self.ax.scatter(
            [t.pos[0] for t in self.task_buffer],
            [t.pos[1] for t in self.task_buffer],
            c=task_colors, marker="x", s=100,
            edgecolors="k", linewidths=1.5, zorder=2
        )

        self.ax.set_xlim(MAPAREA_x1, MAPAREA_x2)
        self.ax.set_ylim(MAPAREA_y1, MAPAREA_y2)
        self.ax.set_xlabel("X")
        self.ax.set_ylabel("Y")
        self.ax.set_title("Симуляция")

        self.fig.canvas.draw()
        self.bg = self.fig.canvas.copy_from_bbox(self.ax.bbox)

    def _on_close(self, event):
        self.running = False

    def update_task_list(self, tasks):
        """Обновление буфера задач визуализатора."""
        self.task_buffer = tasks.copy()
        self._refresh_task_scatter()

    def _refresh_task_scatter(self):
        """Перерисовка scatter задач по буферу."""
        if not self.task_buffer:
            self.task_scatter.set_offsets([])
            self.task_scatter.set_color([])
        else:
            task_pos = np.array([[t.pos[0], t.pos[1]] for t in self.task_buffer])
            task_colors = [self.STATUS_COLORS.get(t.status, "red") for t in self.task_buffer]
            self.task_scatter.set_offsets(task_pos)
            self.task_scatter.set_color(task_colors)

        self.fig.canvas.draw()
        self.bg = self.fig.canvas.copy_from_bbox(self.ax.bbox)

    def update(self, step):
        if not self.running:
            return

        # обновляем позиции агентов
        new_pos = np.array([[a.pos[0], a.pos[1]] for a in self.agents])
        self.agent_scatter.set_offsets(new_pos)

        # обновляем задачи из буфера
        self._refresh_task_scatter()

        # быстрый рендер через blit
        self.fig.canvas.restore_region(self.bg)
        self.ax.draw_artist(self.agent_scatter)
        self.ax.draw_artist(self.task_scatter)
        self.ax.set_title(f"Шаг симуляции {step}")
        self.fig.canvas.blit(self.ax.bbox)
        self.fig.canvas.flush_events()


# ------------------- генерация задач -------------------
def generate_initial_tasks(task_mgr, num_tasks, x1, x2, y1, y2):
    """Генерация нового набора задач."""
    task_mgr.clear_all_tasks()  # очищаем старые задачи перед генерацией
    for i in range(num_tasks):
        task = TaskRecord(
            id=i,
            pos=(uniform(x1, x2), uniform(y1, y2), 0.0),
            trust_required=0.2,
            deadline=100.0,
            sensitivity=0.0
        )
        task_mgr.add_task(task)


# ------------------- график доверия -------------------
def plot_trust(agents_history, agents, step=None):
    plt.ioff()
    plt.figure(figsize=(12, 6))
    malicious_map = {agent.agent_id: getattr(agent, "is_malicious", False) for agent in agents}
    for agent_id, trust_scores in agents_history.items():
        color = 'red' if malicious_map.get(agent_id, False) else 'green'
        plt.plot(trust_scores, color=color, label=f'Agent {agent_id}')
    plt.xlabel("Шаг симуляции")
    plt.ylabel("Уровень доверия")
    plt.ylim(0, 1)
    plt.title(f"Trust over time{'' if step is None else f' (step {step})'}")
    plt.legend()
    plt.show(block=True)


# ------------------- график аудита -------------------
def plot_audit(audit_log):
    counts = {}
    for entry in audit_log:
        key = (entry['agent_id'], entry['decision'])
        counts[key] = counts.get(key, 0) + 1

    agents = sorted(set(a for a, _ in counts.keys()))
    decisions = ['Permit', 'Deny']
    data = {agent: [counts.get((agent, d), 0) for d in decisions] for agent in agents}

    bar_width = 0.35
    x = np.arange(len(agents))
    plt.ioff()
    plt.figure(figsize=(10, 6))
    for i, d in enumerate(decisions):
        plt.bar(x + i * bar_width,
                [data[agent][i] for agent in agents],
                width=bar_width,
                label=d)
    plt.xticks(x + bar_width / 2, [f'Agent {a}' for a in agents])
    plt.xlabel("Агенты")
    plt.ylabel("Количество запросов")
    plt.title("Решения по принятию задач")
    plt.legend()
    plt.show(block=True)
