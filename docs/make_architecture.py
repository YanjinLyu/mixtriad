import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig,ax=plt.subplots(figsize=(10,6.3))
ax.set(xlim=(0,100),ylim=(0,63));ax.axis('off')
def box(x,y,w,h,title,lines,fill='#e8f1f7',c='#123958'):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.15,rounding_size=1.2',linewidth=1.2,edgecolor=c,facecolor=fill))
 ax.text(x+w/2,y+h-3,title,color=c,weight='bold',fontsize=14,ha='center',va='center')
 ax.text(x+w/2,y+(h-4)/2,'\n'.join(lines),color=c,fontsize=12,ha='center',va='center',linespacing=1.3)
def link(x,y,X,Y):
 ax.annotate('',(X,Y),(x,y),arrowprops=dict(arrowstyle='-|>',lw=1.7,color='#426479',mutation_scale=13,shrinkA=1,shrinkB=2))
box(2,51,96,11,'Shared input  •  CSV + YAML',['Validate roles and use the same complete cases across stages.'])
box(2,30,42,15,'1   Regression',['OLS with HC1 standard errors','Count model and VIF diagnostics'])
box(52,30,46,15,'2   Prediction',['Fold-wise encoding and tuning','Held-out permutation importance'],'#E3F5EF','#115E55')
link(23,51,23,45);link(75,51,75,45)
box(52,10,46,12,'3   fsQCA',['Calibrate original values, construct','truth tables and minimise solutions.'],'#E3F5EF','#115E55')
link(75,30,75,22)
ax.text(76.4,26,'Selected conditions',ha='left',va='center',size=10,color='#115E55')
box(2,10,42,12,'Regression output',['Coefficients and diagnostics','do not filter predictive inputs.'])
link(23,30,23,22)
link(23,10,23,6);link(75,10,75,6)
ax.add_patch(FancyBboxPatch((2,.6),96,5.3,boxstyle='round,pad=.15,rounding_size=1',color='#123958'))
ax.text(50,3.25,'Saved outputs    •    Sample counts, tables, figures, anchors and report',ha='center',va='center',size=12,color='white',weight='bold')
fig.subplots_adjust(0,0,1,1)
for ext in ['png','pdf']:fig.savefig('docs/fig_architecture.'+ext,dpi=250)
