"""Plot the LES reference, PSFE reconstruction and pointwise absolute error."""

import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('results/predictions.npz'))
    parser.add_argument('--frame',type=int,default=2)
    parser.add_argument('--out',type=Path,default=Path('figures/les_cylinder'))
    args = parser.parse_args()
    font_manager.findfont('Times New Roman',fallback_to_default=False)
    mpl.rcParams.update({'font.family':'Times New Roman','font.size':8,'axes.linewidth':.65,
                         'pdf.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'custom',
                         'mathtext.rm':'Times New Roman','mathtext.it':'Times New Roman:italic'})
    with np.load(args.data,allow_pickle=False) as data:
        ids = np.flatnonzero(data['frame_ids']==args.frame)
        if len(ids)!=1:
            parser.error('The prediction archive must contain the selected frame.')
        i = ids[0]
        x,y = data['x'],data['y']
        time = data['times'][i]
        panels = [data[k][i] for k in ('reference','fields','absolute_error')]
    fig = plt.figure(figsize=(183/25.4,166/25.4))
    grid = fig.add_gridspec(3,6,width_ratios=(1,1,.065,.075,1,.065),
                           left=.1,right=.938,top=.9,bottom=.07,wspace=.26,hspace=.28)
    fig.text(.51,.967,f'LES cylinder wake at $t={time:.2f}$ s',ha='center',va='center',fontsize=11)
    titles=('Reference field','PSFE reconstruction','Absolute error')
    for row,label in enumerate((r'$u$',r'$v$',r'$p$')):
        ref, pred, err = (p[...,row] for p in panels)
        lower,upper = min(ref.min(),pred.min()),max(ref.max(),pred.max())
        if row==1:
            upper=max(abs(lower),abs(upper))
            lower=-upper
        images=[]
        for j,(col,values) in enumerate(zip((0,1,4),(ref,pred,err))):
            ax=fig.add_subplot(grid[row,col])
            image=ax.imshow(values.T,origin='lower',extent=(x[0],x[-1],y[0],y[-1]),
                            vmin=lower if j<2 else 0,vmax=upper if j<2 else err.max(),
                            cmap='RdBu_r' if j<2 else 'magma',interpolation='bicubic',
                            interpolation_stage='rgba')
            images.append(image)
            ax.set(xticks=(2,3,4),yticks=(-1,0,1))
            ax.tick_params(top=False,right=False,bottom=True,left=True,direction='out',pad=2)
            if row==0:
                ax.set_title(titles[j],fontsize=9,pad=5)
            if row==2:
                ax.set_xlabel(r'$x$')
            if j==0:
                ax.set_ylabel(r'$y$')
                box=ax.get_position()
                fig.text(.026,(box.y0+box.y1)/2,label,va='center',ha='center',fontsize=11)
        for col,image in zip((2,5),(images[0],images[2])):
            bar=fig.colorbar(image,cax=fig.add_subplot(grid[row,col]))
            bar.ax.yaxis.set_major_locator(MaxNLocator(3))
            bar.ax.tick_params(labelsize=7.2,pad=1.5)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.out.with_suffix('.pdf'),dpi=300)
    fig.savefig(args.out.with_suffix('.png'),dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    main()
