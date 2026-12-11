"""Standalone scientific figures from saved aggregate/record JSON; no ML imports."""
import json
from pathlib import Path
import hashlib
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/natural_robustness_audit_v1/exploratory_extension_20261205/analysis_exploratory_20261206'
DEST=ROOT/'reports/figures/natural_robustness_20261206'
NAMES={'glasses':'Real glasses','facial_hair':'Facial hair','pose':'Nonfrontal 3D pose',
       'roll':'In-plane roll','expression':'Nonneutral expression','occlusion':'Real occlusion',
       'exposure':'Exposure detail loss','background':'Busy background',
       'small_area':'Face area <10%','off_center':'Off-center face','small_pixels':'Min. box <64 px'}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    d=json.loads((OUT/'results.json').read_text(encoding='utf-8'));phases=d['phases'];c=phases['combined120']
    DEST.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'svg.fonttype':'none','savefig.dpi':180})
    saved=[]
    def finish(fig,name):
        for ext in ['png','svg','pdf']:
            path=DEST/(name+'.'+ext)
            metadata={'Creator':'Age Intelligence; saved-record exploratory audit','CreationDate':None,'ModDate':None} if ext=='pdf' else {'Date':None} if ext=='svg' else None
            fig.savefig(path,bbox_inches='tight',metadata=metadata);saved.append(path)
        plt.close(fig)
    keys=['glasses','facial_hair','pose','roll','expression','occlusion','exposure','background','small_area','off_center','small_pixels']
    fig,ax=plt.subplots(figsize=(11,6.6));y=np.arange(len(keys));left=np.zeros(len(keys))
    for role,color in [('condition','#2563a6'),('reference','#9ac6b1'),('uncertain','#c5c6cb')]:
        values=[]
        for key in keys:
            v=c['contrasts'][key];label=v[role] if role!='uncertain' else 'uncertain'
            values.append(v['all_input_value_counts'].get(label,0))
        bars=ax.barh(y,values,left=left,color=color,label=role)
        for i,v in enumerate(values):
            if v>=4:ax.text(left[i]+v/2,i,str(v),ha='center',va='center',fontsize=9)
        left+=values
    ax.set(yticks=y,yticklabels=[NAMES[k] for k in keys],xlim=(0,120),xlabel='Number of images (all fixed120; includes excluded and no-face cases)',
           title='Natural conditions and unknowns — exploratory APPA development sample')
    ax.invert_yaxis();ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,-.22));fig.tight_layout();finish(fig,'condition_counts')

    supported=[k for k in keys if c['contrasts'][k]['supported']]
    fig,ax=plt.subplots(figsize=(10.8,5.8));y=np.arange(len(supported))
    for i,k in enumerate(supported):
        v=c['contrasts'][k];a,b=v['condition_group'],v['reference_group']
        ax.plot([a['mae'],b['mae']],[i,i],color='#b4bcc7',lw=2,zorder=1)
        ax.scatter(a['mae'],i,color='#b54838',s=58,label='Condition present' if i==0 else None,zorder=2)
        ax.scatter(b['mae'],i,color='#2563a6',s=58,label='Reference group' if i==0 else None,zorder=2)
        ax.annotate(f"n={a['successful']}",(a['mae'],i),xytext=(0,9),textcoords='offset points',ha='center',color='#923b2f',fontsize=9)
        ax.annotate(f"n={b['successful']}",(b['mae'],i),xytext=(0,-16),textcoords='offset points',ha='center',color='#205887',fontsize=9)
    ax.set(yticks=y,yticklabels=[NAMES[k] for k in supported],xlabel='Mean absolute age error (years)',
        title='Supported descriptive contrasts — single-face unambiguous subset (n=106)')
    ax.set_xlim(0,6);ax.set_ylim(-.7,len(supported)-.3);ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,-.23),ncol=2)
    fig.text(.5,.015,'Each group has >=15 successes. Different, overlapping groups; no causal claim or confidence intervals.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.06,1,1));finish(fig,'supported_mae')

    fig,ax=plt.subplots(figsize=(9.5,4.7));phase_keys=['initial65','extension55','combined120'];bottom=np.zeros(3)
    for band,color in zip(['0-12','13-19','20-39','40-59','60+'],['#80b1d3','#b3de69','#fdb462','#bebada','#fb8072']):
        values=[phases[p]['all_inputs']['age_group_composition'].get(band,0) for p in phase_keys]
        ax.bar(np.arange(3),values,bottom=bottom,label=band,color=color)
        for i,v in enumerate(values):
            if v:ax.text(i,bottom[i]+v/2,str(v),ha='center',va='center',fontsize=9)
        bottom+=values
    ax.set(xticks=range(3),xticklabels=['Initial phase\nn=65, incomplete original audit','Extension phase\nn=55','Combined exploratory\nn=120'],ylabel='Images by recorded real-age group',title='Phase composition differs; groups are not independent studies')
    ax.legend(title='Real age',ncol=5,loc='lower center',bbox_to_anchor=(.5,-.32));fig.tight_layout();finish(fig,'phase_age_composition')

    fig,ax=plt.subplots(figsize=(12.7,10));matrix=np.array([[c['cooccurrence'][a][b]['both_positive'] for b in keys] for a in keys])
    im=ax.imshow(matrix,cmap='Blues',vmin=0)
    for i,a in enumerate(keys):
        for j,b in enumerate(keys):
            v=c['cooccurrence'][a][b]
            ax.text(j,i,f"{v['both_positive']}/{v['both_known_denominator']}",ha='center',va='center',fontsize=7.5,color='white' if matrix[i,j]>matrix.max()*.65 else '#12233b')
    ax.set(xticks=range(len(keys)),yticks=range(len(keys)),xticklabels=[NAMES[k] for k in keys],yticklabels=[NAMES[k] for k in keys],
        title='Co-occurrence counts / pairwise-known images (all120)\nDiagonal = positive count; attributes overlap, unknowns retained')
    plt.setp(ax.get_xticklabels(),rotation=45,ha='right');fig.colorbar(im,ax=ax,label='Both features present (count)',shrink=.75);fig.tight_layout();finish(fig,'cooccurrence')

    rows=json.loads((OUT/'joined_records.json').read_text(encoding='utf-8'));fig,ax=plt.subplots(figsize=(9.5,5.5))
    for eligible,color,marker,label in [(True,'#2563a6','o','Eligible single-face'),(False,'#bd652e','x','Excluded from contrasts; label-face match may be ambiguous')]:
        selected=[r for r in rows if r['status']=='prediction_ready' and ((r['face_count']==1 and r['labels']['manual_face_presence']=='yes' and r['labels']['target_ambiguity']=='no_obvious_ambiguity')==eligible)]
        ax.scatter([r['real_age'] for r in selected],[r['absolute_error'] for r in selected],color=color,marker=marker,s=35,alpha=.8,label=f'{label} (n={len(selected)})')
    for ex in d['top5_eligible_examples']:ax.annotate(ex['sample_id'],(ex['real_age'],ex['absolute_label_prediction_difference']),xytext=(4,4),textcoords='offset points',fontsize=8)
    ax.set(xlabel='Recorded real age (years)',ylabel='Absolute saved prediction − age label (years)',title='Individual saved-record errors (119 successes; one no-face input omitted from points)')
    ax.legend(fontsize=8);ax.grid(alpha=.2);fig.tight_layout();finish(fig,'individual_errors')
    metadata=dict(plotting_only=True,new_inference=False,python=sys.version,matplotlib=matplotlib.__version__,numpy=np.__version__,
        input_results_sha256=sha(OUT/'results.json'),script_sha256=sha(Path(__file__)),files={str(p.relative_to(ROOT)):sha(p) for p in saved})
    (OUT/'figure_manifest.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print('Saved five scientific figures as PNG/SVG/PDF:',DEST)


if __name__=='__main__':main()
