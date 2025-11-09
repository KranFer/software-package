class DataLogger:
    def __init__(self, enabled=True):
        self.enabled = enabled

    def log_agent(self, agent_id: int, data: dict):
        """
        data: {"pos":(x,y,z),"vel":(vx,vy,vz),"acc":(ax,ay,az),"status":str,"trust_scores":dict,"policy_decisions":list,"auction_events":list}
        """
        pass
