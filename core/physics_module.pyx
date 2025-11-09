cdef class PhysicsModule:
    def __cinit__(self):
        pass

    cpdef void update_motion(self, object agent, double dt):
        """
        Обновляет позицию и скорость агента по ускорению
        agent: AgentCore
        """
        cdef double px, py, pz
        cdef double vx, vy, vz
        cdef double ax, ay, az

        px, py, pz = agent.pos
        vx, vy, vz = agent.vel
        ax, ay, az = agent.acc

        # обновление скорости
        vx += ax * dt
        vy += ay * dt
        vz += az * dt
        agent.vel = (vx, vy, vz)

        # обновление позиции
        px += vx * dt
        py += vy * dt
        pz += vz * dt
        agent.pos = (px, py, pz)
