"""Fig. 1 of the report: the ROS 2 node graph. Standard library only.

Run from the repository root:  python docs/report_figures/make_node_graph.py
Writes node_graph.svg here. The PNG in the report is this SVG rendered at 6 pixels per point.
Grey boxes: our nodes. White: third-party.
"""
BW, BH = 76.0, 19.5            # box size, pt
DX, DY = 84.0, 27.5            # centre spacing
cols = [BW/2 + 1, BW/2 + 1 + DX, BW/2 + 1 + 2*DX]
rows = [BH/2 + 1 + k*DY for k in range(4)]
W = cols[2] + BW/2 + 1; H = rows[3] + BH/2 + 1
nodes = {
 "gz":  (0,0,"Gazebo + TurtleBot3","/scan, /odom",False,False),
 "slam":(1,0,"slam_toolbox","/map, map to odom",False,False),
 "loc": (2,0,"localization_node","particle filter: /tdgh/pf_pose",True,True),
 "obj": (0,1,"object_node","/tdgh/seen_objects",True,True),
 "fr":  (1,1,"frontier_node","/tdgh/frontiers",True,True),
 "pln": (2,1,"planner_node","A*: /tdgh/compute_path",True,True),
 "llm": (0,2,"llm_node","action /tdgh/rank_frontiers",True,True),
 "mis": (1,2,"mission_node","decision loop and shield",True,True),
 "pol": (2,2,"policy_node","service /tdgh/decide",True,True),
 "bat": (0,3,"battery_node","/tdgh/battery",True,True),
 "nav": (1,3,"Nav2","navigate_to_pose, follow_path",False,False),
 "log": (2,3,"episode_logger_node","one CSV row per episode",True,True),
}
def c(n): return cols[nodes[n][0]], rows[nodes[n][1]]
def anchor(n, a):
    x,y = c(n); hx, hy = BW/2, BH/2
    return {"e":(x+hx,y),"w":(x-hx,y),"n":(x,y-hy),"s":(x,y+hy),"ne":(x+hx,y-hy),"nw":(x-hx,y-hy),"se":(x+hx,y+hy),"sw":(x-hx,y+hy)}[a]
edges = [("gz","e","slam","w",0),("slam","e","loc","w",0),("slam","s","fr","n",0),("slam","sw","obj","ne",0),("obj","e","fr","w",0),
         ("fr","s","mis","n",0),("llm","e","mis","w",1),("mis","e","pol","w",1),("mis","ne","pln","sw",1),("mis","s","nav","n",0),
         ("llm","s","bat","n",0),("bat","ne","mis","sw",0),("mis","se","log","nw",0)]
o = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %.1f %.1f" width="%.1fpt" height="%.1fpt">' % (W,H,W,H),
     '<defs><marker id="a" viewBox="0 0 10 10" refX="9.2" refY="5" markerWidth="5.2" markerHeight="5.2" orient="auto-start-reverse"><path d="M0,1 L10,5 L0,9 z" fill="#000"/></marker></defs>',
     '<rect width="100%" height="100%" fill="#fff"/>']
for a,aa,b,ba,both in edges:
    x1,y1 = anchor(a,aa); x2,y2 = anchor(b,ba)
    o.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#000" stroke-width="0.7" marker-end="url(#a)"%s/>' % (x1,y1,x2,y2,' marker-start="url(#a)"' if both else ''))
for n,(ci,ri,name,sub,ours,mono) in nodes.items():
    x,y = c(n)
    o.append('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" rx="1.2" fill="%s" stroke="#000" stroke-width="0.6"/>' % (x-BW/2,y-BH/2,BW,BH,"#e9e9e9" if ours else "#fff"))
    fam = "Courier New, monospace" if mono else "Times New Roman, serif"
    o.append('<text x="%.1f" y="%.1f" text-anchor="middle" font-family="%s" font-size="%s">%s</text>' % (x,y-1.3,fam,"6.3" if mono else "7.2",name))
    o.append('<text x="%.1f" y="%.1f" text-anchor="middle" font-family="Times New Roman, serif" font-size="5.4">%s</text>' % (x,y+6.2,sub))
o.append('</svg>')
import os
here = os.path.dirname(os.path.abspath(__file__))
open(os.path.join(here,'node_graph.svg'),'w').write("\n".join(o))
print("written:", os.path.join(here, "node_graph.svg"))
