# cython: language_level=3
import random
cimport cython

cdef class BehaviorModule:
    cdef public tuple target_vel
    cdef public double max_speed
    cdef public double max_acc

    def __cinit__(self):
        self.target_vel = (0.0, 0.0, 0.0)
        self.max_speed = 15.0
        self.max_acc = 5.0  # при необходимости можно менять

    cpdef void set_target_vel(self, double vx, double vy, double vz):
        self.target_vel = (vx, vy, vz)

    cpdef void update_behavior(self, object agent, double dt):
        cdef double ax, ay, az
        cdef double vx, vy, vz
        cdef double dvx, dvy, dvz

        vx, vy, vz = agent.vel

        # --- оптимизированный путь для хаотичного движения ---
        cdef bint is_mal = getattr(agent, "is_malicious", False)
        cdef str mal_type = getattr(agent, "malicious_type", "none")
        cdef double mal_level = float(getattr(agent, "malicious_level", 0.5))
        cdef double jitter

        if is_mal and mal_type == "chaotic_motion":
            # Враждебное хаотичное движение — более "агрессивное", быстрые рывки
            jitter = max(0.5, mal_level) * self.max_acc  # увеличиваем амплитуду хаотичности
            r = 2.0 * jitter
            # добавляем рандомные рывки, с небольшой вероятностью ускорения по направлению к цели
            ax = (random.random() - 0.5) * r
            ay = (random.random() - 0.5) * r
            az = (random.random() - 0.5) * r

            # случайная подстройка к цели, чтобы не уходило полностью в хаос
            if random.random() < 0.4:
                dvx = self.target_vel[0] - vx
                dvy = self.target_vel[1] - vy
                dvz = self.target_vel[2] - vz
                ax += self._clamp(dvx / dt, -self.max_acc, self.max_acc) * 0.5
                ay += self._clamp(dvy / dt, -self.max_acc, self.max_acc) * 0.5
                az += self._clamp(dvz / dt, -self.max_acc, self.max_acc) * 0.5
        else:
            # нормальное поведение: движение к target_vel
            dvx = self.target_vel[0] - vx
            dvy = self.target_vel[1] - vy
            dvz = self.target_vel[2] - vz

            # ограничение ускорения через встроенные функции Cython
            ax = self._clamp(dvx / dt, -self.max_acc, self.max_acc)
            ay = self._clamp(dvy / dt, -self.max_acc, self.max_acc)
            az = self._clamp(dvz / dt, -self.max_acc, self.max_acc)

        agent.acc = (ax, ay, az)

    @cython.inline
    cdef double _clamp(self, double val, double min_val, double max_val):
        if val < min_val:
            return min_val
        elif val > max_val:
            return max_val
        return val
