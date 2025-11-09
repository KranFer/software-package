# main_sim.py
import csv
import os
import time
from random import uniform
from typing import List, Dict, Any
import json
import nacl.signing
import datetime

from access.capability import CapabilityToken, issue_ct, verify_ct
from access.policy_engine import PolicyEngine
from access.audit_logger import AuditLogger
from task.regional_task_manager import RegionalTaskManager, TaskRecord
from comm.secure_comm import SecureComm
from trust.trust_engine import TrustEngine
from trust.model_loader import ModelLoader

from core.agent_core import AgentCore
from core.behavior_module import BehaviorModule
from core.physics_module import PhysicsModule
from sim.visualization import RealTimeVisualizer, plot_trust, plot_audit

from access.pep import PEP
from access.ra_manager import RAManager

# ------------------------ AREAS ------------------------
SPAWNAREA_x1, SPAWNAREA_x2 = 50, 450
SPAWNAREA_y1, SPAWNAREA_y2 = 50, 450
TASKAREA_x1, TASKAREA_x2 = 50, 450
TASKAREA_y1, TASKAREA_y2 = 50, 450
MAPAREA_x1, MAPAREA_x2 = 0, 500
MAPAREA_y1, MAPAREA_y2 = 0, 500

# ---------------------- INITIALIZATION ----------------------
def init_simulation(config_path: str) -> Dict[str, Any]:
    # ---------- задачи ----------
    task_mgr = RegionalTaskManager()
    for i in range(600):
        task = TaskRecord(
            id=i,
            pos=(uniform(TASKAREA_x1, TASKAREA_x2),
                 uniform(TASKAREA_y1, TASKAREA_y2),
                 0.0),
            trust_required=0.5,
            deadline=100.0,
            sensitivity=0.0
        )
        task_mgr.add_task(task)

    # ---------- модель доверия ----------
    in_dim = 10  # acc(3) + pos(3) + vel(3) + extra
    model_loader = ModelLoader(model_path="./models/final_CAMGAT.pt", in_dim=in_dim)
    trust_engine = TrustEngine(window_size=15, max_neighbors=20, in_dim=in_dim, model_loader=model_loader)

    # ---------- коммуникации и аудит ----------
    secure_comm = SecureComm(trust_engine, min_trust_neighbor=0.0)
    pdp = PolicyEngine(f"{config_path}/policy.yaml")
    audit_logger = AuditLogger(path=f"{config_path}/audit.log")

    # ---------- агенты ----------
    agents: List[AgentCore] = []
    for i in range(15):
        is_malicious = (i >= 10)  # последние 5 вредоносные
        malicious_type = "chaotic_motion" if is_malicious else "none"
        agent = AgentCore(
            agent_id=i,
            did=f"agent{i}".encode(),
            role="worker",
            region_id=0,
            trust_engine=trust_engine,
            is_malicious=is_malicious,
            malicious_type=malicious_type,
            malicious_level= 1 if is_malicious else 0.0
        )
        agent.pos = (uniform(SPAWNAREA_x1, SPAWNAREA_x2),
                     uniform(SPAWNAREA_y1, SPAWNAREA_y2),
                     0.0)
        agent.distance_traveled = 0.0  # инициализация пути
        agents.append(agent)

    return {
        "agents": agents,
        "task_mgr": task_mgr,
        "trust_engine": trust_engine,
        "secure_comm": secure_comm,
        "pdp": pdp,
        "audit_logger": audit_logger
    }

# ---------------------- SIMULATION LOOP ----------------------
def run_simulation(sim_state: Dict[str, Any], steps: int = 5000):
    agents: List[AgentCore] = sim_state["agents"]
    task_mgr = sim_state["task_mgr"]
    pdp = sim_state["pdp"]
    audit_logger = sim_state["audit_logger"]
    trust_engine = sim_state["trust_engine"]

    ra_mgr = RAManager(
        did=b"ra0",
        sk=b"sk_dummy_32bytes_123456789012345",
        pk=b"pk_dummy_32bytes_123456789012345",
        task_mgr=task_mgr,
        pdp=pdp
    )
    pep = PEP(
        pdp=pdp,
        ra_proxy=ra_mgr,
        audit=audit_logger,
        trust_engine=trust_engine,
        min_trust_broadcast=0.0
    )

    behavior = BehaviorModule()
    physics = PhysicsModule()
    visualizer = RealTimeVisualizer(
        agents, list(task_mgr.all_tasks()),
        MAPAREA_x1, MAPAREA_x2, MAPAREA_y1, MAPAREA_y2
    )

    dt = 1
    current_tasks = {agent.agent_id: None for agent in agents}
    max_trust_step = 1
    update_interval = 6

    total_tasks_assigned = 0
    total_tasks_completed = 0
    total_tasks_returned = 0
    cumulative_trust_sum = 0.0
    task_id_counter = max(task_mgr.tasks.keys(), default=-1) + 1

    # Список метрик задач для логирования
    task_metrics = []

    # ---------- история доверия ----------
    agents_history = {agent.agent_id: [] for agent in agents}

    for step in range(steps):
        if not visualizer.running:
            print("Simulation stopped by closing the window.")
            break

        ts = time.time()

        # ------------------- наблюдения и TrustEngine -------------------
        for agent in agents:
            obs_self = {
                "pos": agent.pos,
                "vel": agent.vel,
                "acc": agent.acc,
                "status": getattr(agent, "status", 0)
            }
            obs_neighbors = {
                neighbor.agent_id: {
                    "pos": neighbor.pos,
                    "vel": neighbor.vel,
                    "acc": neighbor.acc,
                    "status": getattr(neighbor, "status", 0)
                }
                for neighbor in agents
                if neighbor.agent_id != agent.agent_id and
                   ((dx := neighbor.pos[0] - agent.pos[0]) ** 2 +
                    (dy := neighbor.pos[1] - agent.pos[1]) ** 2 +
                    (dz := neighbor.pos[2] - agent.pos[2]) ** 2) ** 0.5 <= 50.0
            }
            trust_engine.push_observation(agent.agent_id, obs_self, obs_neighbors)

        # ------------------- возврат задач заражёнными -------------------
        for agent in agents:
            if agent.is_malicious and agent.current_task is not None:
                agent.mal_task_counter += 1
                if agent.mal_task_counter >= task_mgr.mal_task_timeout:
                    task_mgr.mark_returned(agent.current_task.id, agent.agent_id, ts, "malicious_timeout")
                    task_metrics.append({
                        "step": step,
                        "time": ts,
                        "agent_id": agent.agent_id,
                        "task_id": agent.current_task.id,
                        "type": "returned",
                        "duration": 0.0,
                        "distance": agent.distance_traveled,
                        "trust": agent.trust_score,
                        "label": "attack" if agent.is_malicious else "normal"
                    })
                    agent.mal_task_counter = 0
                    current_tasks[agent.agent_id] = None
                    agent.current_task = None
                    agent.distance_traveled = 0.0
                    total_tasks_returned += 1

        # ------------------- инференс доверия батчем -------------------
        trust_engine.step(global_step=step, update_interval=update_interval)
        for agent in agents:
            new_trust = trust_engine.get_trust(agent.agent_id)
            prev_trust = getattr(agent, "trust_score", 0.5)
            agent.trust_score = max(prev_trust - max_trust_step, min(prev_trust + max_trust_step, new_trust))
            agents_history[agent.agent_id].append(agent.trust_score)  # запись в историю

        # ------------------- выполнение и назначение задач -------------------
        for agent in agents:
            if current_tasks[agent.agent_id] is None:
                subj = {"agent_id": agent.agent_id, "trust_score": agent.trust_score, "pos": agent.pos}
                ctx = {"ts": ts}
                task = task_mgr.assign_next_task(subj, ctx, cooldown_steps=3)
                if task:
                    current_tasks[agent.agent_id] = task
                    agent.current_task = task
                    agent.distance_traveled = 0.0
                    total_tasks_assigned += 1
                    task_metrics.append({
                        "step": step,
                        "time": ts,
                        "agent_id": agent.agent_id,
                        "task_id": task.id,
                        "type": "assigned",
                        "duration": 0.0,
                        "distance": 0.0,
                        "trust": agent.trust_score,
                        "label": "attack" if agent.is_malicious else "normal"
                    })

            # движение к задаче
            task = current_tasks[agent.agent_id]
            if task:
                dx, dy, dz = task.pos[0] - agent.pos[0], task.pos[1] - agent.pos[1], task.pos[2] - agent.pos[2]
                dist = (dx**2 + dy**2 + dz**2)**0.5
                if dist > 0:
                    speed = min(dist, behavior.max_speed)
                    vx, vy, vz = dx / dist * speed, dy / dist * speed, dz / dist * speed
                    behavior.set_target_vel(vx, vy, vz)
                else:
                    speed = 0.0
                    behavior.set_target_vel(0.0, 0.0, 0.0)

                behavior.update_behavior(agent, dt)
                physics.update_motion(agent, dt)

                # накопление пути
                agent.distance_traveled += speed * dt

                if dist < 1.0:
                    task_mgr.mark_completed(task.id, ts)
                    current_tasks[agent.agent_id] = None
                    agent.current_task = None
                    total_tasks_completed += 1
                    cumulative_trust_sum += agent.trust_score
                    task_metrics.append({
                        "step": step,
                        "time": ts,
                        "agent_id": agent.agent_id,
                        "task_id": task.id,
                        "type": "completed",
                        "duration": ts - ctx["ts"],
                        "distance": agent.distance_traveled,
                        "trust": agent.trust_score,
                        "label": "attack" if agent.is_malicious else "normal"
                    })
                    agent.distance_traveled = 0.0

        # ------------------- генерация нового батча задач -------------------
        if not task_mgr.has_pending():
            num_new_tasks = 100
            for i in range(num_new_tasks):
                task = TaskRecord(
                    id=task_id_counter,
                    pos=(uniform(TASKAREA_x1, TASKAREA_x2), uniform(TASKAREA_y1, TASKAREA_y2), 0.0),
                    trust_required=0.5,
                    deadline=ts + 100.0,
                    sensitivity=0.0
                )
                task_mgr.add_task(task)
                task_id_counter += 1
            print(f"[Step {step}] Generated {num_new_tasks} new tasks.")
            task_list = list(task_mgr.all_tasks())
            visualizer.update_task_list(task_list)
            for agent_id in current_tasks:
                current_tasks[agent_id] = None

        visualizer.update(step)

    # ------------------- вывод метрик -------------------
    print("\n=== Simulation Metrics ===")
    print(f"Steps simulated: {step + 1}")
    print(f"Total tasks assigned: {total_tasks_assigned}")
    print(f"Total tasks completed: {total_tasks_completed}")
    print(f"Total tasks returned by malicious agents: {total_tasks_returned}")
    if total_tasks_completed > 0:
        avg_trust = cumulative_trust_sum / total_tasks_completed
        print(f"Average trust of completed tasks: {avg_trust:.3f}")
    else:
        print("Average trust of completed tasks: N/A")

    # Лог всех задач с шагом
    print("\n=== Sample Task Metrics ===")
    for entry in task_metrics[:10]:
        print(entry)

    # --- сохранение метрик задач в CSV с временем в имени файла ---
    timestamp = int(time.time())
    csv_path = f"./task_metrics_{timestamp}.csv"
    with open(csv_path, "w", newline="") as csvfile:
        fieldnames = ["step", "time", "agent_id", "task_id", "type", "duration", "distance", "trust", "label"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for entry in task_metrics:
            writer.writerow(entry)
    print(f"Task metrics saved to {csv_path}")

    # Вывод аудита
    entries = audit_logger.get_all_entries()
    print("Sample audit entries:", entries[:5])

    # Графики доверия и аудита
    plot_trust(agents_history, agents)
    plot_audit(entries)

# ---------------------- MAIN ----------------------
if __name__ == "__main__":
    sim_state = init_simulation(config_path="./config")
    run_simulation(sim_state, steps=1000)
