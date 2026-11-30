# Published on /tdgh/decision by mission_node at every decision point (for logging / rosbag).
# Action values match core.types.Action.
uint8 FOLLOW_PLANNER=0
uint8 ASK_WAIT=1
uint8 ASK_DRIVE=2
uint8 RETURN_DOCK=3

std_msgs/Header header
uint32 step                    # decision index within the episode
float32[] observation          # core.types.OBS_FIELDS order
uint8 requested_action         # what the policy asked for
uint8 action                   # what was executed (after the safety shield)
bool shield_intervened
float32[] q_values             # empty for rule-based policies
string policy                  # policy name, e.g. "dqn", "rule"
