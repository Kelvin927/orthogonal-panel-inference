"""Redraw the same 18 saved cells with an honest, shared-scale small multiple.

This changes visual encoding, not estimates or uncertainty. The new figure
uses the actual A4/1.25-inch manuscript text width, eleven-point serif labels,
three sample-size columns and directly labelled scenario rows. All panels
show [0,1]; no broken or silently changing axis is used. No models are fitted.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import pymupdf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=HERE/'coverage_cells.json')
    parser.add_argument('--output',type=Path,required=True,
                        help='New PDF path; existing PDF/PNG/JSON files are refused.')
    args=parser.parse_args()
    SOURCE=args.input.resolve();OUT=args.output.resolve()
    if OUT.suffix.lower()!='.pdf':parser.error('Output must have a .pdf suffix.')
    if any(OUT.with_suffix(suffix).exists() for suffix in ['.pdf','.png','.json']):
        parser.error('Choose new output paths; reference files are never overwritten.')
    saved=json.loads(SOURCE.read_text());cells=saved['cells']
    assert len(cells)==18
    kpsewhich=shutil.which('kpsewhich') or '/Library/TeX/texbin/kpsewhich'
    located=subprocess.check_output([kpsewhich,'texgyretermes-regular.otf'],text=True).strip()
    font=Path(located)
    if not located or not font.is_file():
        raise RuntimeError('Install the TeX Gyre font package before redrawing the figure.')
    font_manager.fontManager.addfont(str(font))
    name=font_manager.FontProperties(fname=str(font)).get_name()
    # PGF lets XeLaTeX embed the OpenType CFF font with its correct PDF type.
    # Matplotlib's native type-42 path mislabels this particular OTF font.
    xelatex=shutil.which('xelatex') or '/Library/TeX/texbin/xelatex'
    if not Path(xelatex).is_file():raise RuntimeError('XeLaTeX is required.')
    os.environ['PATH']=str(Path(xelatex).parent)+os.pathsep+os.environ.get('PATH','')
    plt.rcParams.update({'font.family':name,'font.size':11,'axes.labelsize':11,
        'xtick.labelsize':11,'ytick.labelsize':11,'pdf.fonttype':42,'ps.fonttype':42,
        'pgf.texsystem':'xelatex','pgf.rcfonts':False,
        'pgf.preamble':r'\usepackage{unicode-math}\setmainfont{texgyretermes-regular.otf}\setmathfont{texgyretermes-math.otf}'})
    width=(210/25.4)-2*1.25
    fig,axes=plt.subplots(1,3,figsize=(width,3.55),sharey=True)
    fig.subplots_adjust(left=.335,right=.985,bottom=.17,top=.89,wspace=.24)
    scenarios=['oracle_random_scale','training_random_scale','full_random_scale',
               'full_weak_gap','nuisance_boundary','full_random_mean']
    labels=['Oracle, random scale','Honest, random scale','Full, random scale',
            'Full, weak gap','Nuisance boundary','Full, random mean']
    ys=[6,5,4,2,1,0]
    for ax,n in zip(axes,[100,400,1000]):
        for scenario,y in zip(scenarios,ys):
            r=next(c for c in cells if c['scenario']==scenario and c['units']==n)
            ax.hlines(y,max(0,r['wilson_low']),min(1,r['wilson_high']),color='.12',linewidth=.9)
            ax.plot(r['coverage'],y,'o',ms=3.5,color='.1',clip_on=False)
        ax.axvline(.95,color='.35',lw=.7,ls=(0,(1.3,2.2)))
        ax.set_xlim(-.025,1.025);ax.set_ylim(-.5,6.6)
        ax.set_xticks([0,.5,1],labels=['0','0.5','1'])
        ax.set_title('$N = '+f'{n:,}'.replace(',',r'{,}')+'$',fontsize=11,pad=9)
        ax.tick_params(axis='both',length=2.5,width=.5)
        for side in ['top','right','left']:ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_linewidth(.5)
        ax.tick_params(axis='y',length=0)
        ax.axhline(3,color='.78',lw=.4)
    axes[0].set_yticks(ys,labels=labels)
    axes[0].tick_params(axis='y',pad=7)
    fig.text(.335,.035,'Coverage of nominal 95% intervals',fontsize=11,ha='left')
    OUT.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(OUT,backend='pgf',metadata={'Title':'Archived coverage: common-scale sample-size panels',
        'Author':None,'Creator':None,'Producer':None,'CreationDate':None,'ModDate':None})
    plt.close(fig)
    # Preview the delivered PDF itself, not Agg's different math renderer.
    with pymupdf.open(OUT) as rendered:
        rendered[0].get_pixmap(matrix=pymupdf.Matrix(240/72,240/72)).save(OUT.with_suffix('.png'))
    record=dict(status='REENCODED_SAVED_CELLS_NOT_NEW_EXPERIMENT',
        source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        original_simulation_sha256=saved['source_sha256'],cells=cells,
        point_size=11,canvas_inches=[width,3.55],shared_x_scale=[0,1],
        numeric_cells_and_Wilson_limits_unchanged=True,new_fits=0,new_simulation_draws=0,
        PDF_sha256=hashlib.sha256(OUT.read_bytes()).hexdigest())
    OUT.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(dict(cells=len(cells),point_size=11,output=str(OUT)),indent=2))


if __name__=='__main__':main()
