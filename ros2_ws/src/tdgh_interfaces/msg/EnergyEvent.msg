# Published on /tdgh/energy_events by anything that spends energy outside driving/idle
# (today: llm_node after each query). battery_node drains the battery on each event.
std_msgs/Header header
string SOURCE_LLM="llm"
string source                  # SOURCE_* constant
float32 energy_wh              # measured energy; 0 means "use the battery model's default cost"
float32 duration_s
