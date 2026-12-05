# Published by the mission behavior tree at every tick change.
std_msgs/Header header
string intent          # intent being executed (GO_HOME, FETCH_OBJECT, ...) or IDLE
string active_node     # name of the deepest running behavior
string status          # RUNNING | SUCCESS | FAILURE | IDLE
string detail          # human readable reason / escalation text
string tree_ascii      # snapshot of the tree (py_trees unicode render)
