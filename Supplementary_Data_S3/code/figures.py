"""Plot measured traits, model results, and recorded seed images."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, Rectangle, FancyBboxPatch
from PIL import Image
import pandas as pd
from common import OUT,S1,S2,save,inputs
import matplotlib.colors as mc
from matplotlib.lines import Line2D

navy='#18334D'; sea='#08877F'; marine='#3567A4'; rust='#CF6246'; ochre='#CC913E'; soft='#B7CAD4'
bluegrey='#49647C'
palette=[sea,marine,rust,'#665E94',ochre]
cmap=LinearSegmentedColormap.from_list('depth',['#F1F6F5','#B8DEDA','#6AAEAF','#306F8A','#173C61'])
div=LinearSegmentedColormap.from_list('two',['#BB503E','#F2B499','#FAF9F4','#A8DCCF','#087471'])
plt.rcParams.update({'font.family':'Times New Roman','font.size':11.8,'axes.spines.top':False,
 'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':soft,'axes.labelcolor':navy,
 'xtick.color':navy,'ytick.color':navy,'text.color':navy,'axes.axisbelow':True,'ytick.major.size':0,
 'xtick.major.size':0,'legend.frameon':False,'axes.labelpad':6,'figure.facecolor':'white',
 'savefig.facecolor':'white','axes.titleweight':'bold','axes.titlesize':12.5})
F=OUT.parent/'figures' if OUT.name=='results' else OUT/'figures'
F.mkdir(exist_ok=True)
d,m,groups=inputs()
lookup=m.set_index('seed_id')
get=lambda k:pd.read_csv(OUT/(k+'.csv'))
models=['SVM92','SVM68','RF92','HGB92','ResNet18-SVM']
mn=['SVM · 92','SVM · 68','Random forest','Boosting','ResNet + SVM']
def finish(f,key):
    f.savefig(F/(key+'.tiff'),dpi=500,pil_kwargs={'compression':'tiff_lzw'},bbox_inches='tight',pad_inches=.065)
    plt.close(f)
def heat(ax,vals,rows,cols,pct=False,cm=cmap,lo=0,hi=100,fs=10.5,rotate=False):
    ax.imshow(vals,aspect='auto',cmap=cm,vmin=lo,vmax=hi,interpolation='none')
    ax.set_xticks(range(len(cols)),cols,rotation=28 if rotate else 0,fontsize=10.7)
    ax.set_yticks(range(len(rows)),rows,fontsize=11)
    ax.xaxis.tick_top()
    for j,row in enumerate(vals):
        for k,v in enumerate(row):
            rgb=cm((v-lo)/(hi-lo))[:3]
            dark=np.dot(rgb,[.299,.587,.114])<.55
            val=f'{v:.2f}' if pct else f'{v:.3f}'
            ax.text(k,j,val.replace('-','−'),ha='center',va='center',color='white' if dark else navy,fontsize=fs)
    ax.set_xticks(np.arange(.5,len(cols)),minor=True)
    ax.set_yticks(np.arange(.5,len(rows)),minor=True)
    ax.tick_params(which='minor',length=0)
    ax.grid(which='minor',color='white',lw=1.35)
    for e in ax.spines.values():e.set_visible(False)
def get_image(k):
    r=lookup.loc[k]
    with Image.open(S1/r.image_path) as im:rgb=np.array(im.convert('RGB'))
    with Image.open(S1/r.mask_path) as mask:fg=np.asarray(mask)>0
    return rgb,fg
samples=[]
def seed(ax,k,outline=False):
    rgb,fg=get_image(k)
    x=np.where(fg[:,:,None],rgb,247).astype('uint8')
    ax.imshow(x)
    if outline: ax.contour(fg,levels=[.5],colors=[sea],linewidths=.55)
    ax.set_xlim(38,192);ax.set_ylim(221,9)
    ax.axis('off')
def grid(a,orientation='x'):
    a.grid(axis=orientation,color='#E1E9ED',lw=.72)
def dot(c,label,marker='o'):
    return Line2D([],[],marker=marker,ms=7,ls='',mfc=c,mec='white',mew=.6,label=label)
def gradbar(a,x,y,w,c):
    top=np.array(mc.to_rgb(c));bottom=top*.42+.58
    ramp=np.linspace(bottom,top,160)
    a.imshow(ramp[:,None,:],extent=[x-w/2,x+w/2,0,y],origin='lower',aspect='auto',zorder=2)
def workflow():
    """One accepted specimen per harvest. The lower row follows a single image ID."""
    import sys,cv2
    sys.path.insert(0,str(S1/'code'))
    from phenotype_core import masked_glcm,morphology,color_features
    sys.path.pop(0)
    W,H=686,298
    f=plt.figure(figsize=(W/72,H/72))
    a=f.add_axes([0,0,1,1]);a.set_xlim(0,W);a.set_ylim(0,H);a.axis('off')
    def txt(x,y,s,size=12,c=navy,b=False,ha='center',**kw):
        a.text(x,y,s,ha=ha,va='center',fontsize=size,color=c,weight='bold'if b else 'normal',**kw)
    def line(x,y,r,t,c=soft,lw=.8,**kwargs):
        a.plot([x,r],[y,t],color=c,lw=lw,solid_capstyle='butt',**kwargs)
    def area(x,y,w,h,c):
        a.add_patch(Rectangle((x,y),w,h,facecolor=c,lw=0))
    def photo(rgb,fg,cx,cy,scale):
        v,u=np.where(fg)
        x,y=np.mean([u.min(),u.max()]),np.mean([v.min(),v.max()])
        ar=np.dstack((rgb,fg.astype('uint8')*255))
        ax=f.add_axes([(cx-(x+.5)*scale)/W,(cy-(229-y+.5)*scale)/H,230*scale/W,230*scale/H])
        ax.imshow(ar,interpolation='bilinear');ax.axis('off')
    order=['HENAN ZL','LIAON LHY','LIAON MZHY','LIAON XQY','NJFU 895','SHANXI QZ','SHANXI XY']
    colors=[marine,'#177C80','#177C80','#177C80','#725C96','#2E6890','#2E6890']
    widths=[86,79,93,84,138,87,87]
    x=4
    for ix,(v,w,col) in enumerate(zip(order,widths,colors)):
        sub=d[d.variety==v]
        gr=list(sub.groupby('batch',sort=True))
        txt(x+w/2,286,v,12.3,col,True)
        line(x,275,x+w,275,col,1.45)
        for j,(batch,t) in enumerate(gr):
            row=t.loc[(t.area_mm2-t.area_mm2.median()).abs().idxmin()]
            sid=row.seed_id
            samples.append(dict(figure='1',seed_id=sid,criterion='closest to harvest median projected area'))
            rgb,fg=get_image(sid)
            cx=x+(w*(j+.5)/len(gr))
            if batch=='SHANXI QZ-1':
                focus=row
                area(cx-19,181,38,91,'#E2F3F1')
            photo(rgb,fg,cx,235,.382)
            txt(cx,190,batch.split()[-1],11.8,sea if batch=='SHANXI QZ-1'else navy,True)
        x+=w+4
    assert len(samples)==13 and focus.seed_id=='SHANXI QZ-1-153'
    line(8,165,8+50*.382,165,navy,2.8)
    txt(32,165,'1 mm',12,navy,False,'left')
    txt(82,165,'7 sources     13 harvests     2,426 images',13.2,navy,True,'left')
    txt(674,165,'92 descriptors',13.2,navy,True,'right')
    area(355,150,205,29,'#E2F3F1')
    txt(457,164.5,focus.seed_id,13.7,'#006F6C',True)
    line(4,146,682,146,'#AAC5CF',.9)
    for x in (230,460):
        line(x,9,x,136,'#C8DBE3',.9)
    rgb,fg=get_image(focus.seed_id)
    m0=morphology(fg);h0=color_features(rgb,fg)
    assert all(abs(float(focus[key])-val)<1e-6 for box in [m0,h0] for key,val in box.items())
    txt(115,129,'Morphology  (11)',14.7,marine,True)
    txt(345,129,'Color  (57)',14.7,sea,True)
    txt(571,129,'Texture  (24)',14.7,'#70528F',True)
    # Dimensions are the lengths of the two sides of the oriented bounding rectangle.
    q=np.asarray(fg,dtype='uint8')
    cont=max(cv2.findContours(q,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0],key=cv2.contourArea)
    (xx,yy),(w,h),theta=cv2.minAreaRect(cont)
    support=abs(np.cos(np.deg2rad(theta)))+abs(np.sin(np.deg2rad(theta)))
    corners=cv2.boxPoints(((xx,yy),(w+support,h+support),theta))
    rect=f.add_axes([6/W,10/H,87/W,102/H])
    rect.contourf(fg.astype(float),levels=(.5,1.5),colors=[marine],antialiased=True)
    rect.add_patch(plt.Polygon(corners,fill=False,ec='#487A99',lw=1.15,ls='--'))
    rect.set_xlim(xx-70,xx+70);rect.set_ylim(yy+82,yy-82)
    rect.set_aspect('equal');rect.axis('off')
    for y,n,v in [(95,'Length',f'{focus.length_mm:.2f} mm'),(63,'Width',f'{focus.width_mm:.2f} mm'),(31,'Area',f'{focus.area_mm2:.2f} mm²')]:
        txt(94,y,n,12.6,navy,False,'left');txt(219,y,v,12.6,marine,True,'right')
    # Equal-width saturation bins in [0,1], normalized within the foreground.
    vals=np.array([focus[f's_hist_{i:02d}']for i in range(16)])*100
    assert np.isclose(vals.sum(),100)
    chart=f.add_axes([269/W,46/H,175/W,61/H])
    for n in [0,10,20]:chart.axhline(n,color='#D5E5E9',lw=.7,zorder=0)
    sc=LinearSegmentedColormap.from_list('sat',['#BBDDD8','#01837F','#0F464B'])
    chart.bar((np.arange(16)+.5)/16,vals,.054,color=sc(np.linspace(.07,.99,16)),zorder=2)
    chart.set_xlim(0,1);chart.set_ylim(0,23)
    chart.set_xticks([0,.5,1],['0','0.5','1'])
    chart.set_yticks([10,20],['10%','20%'])
    chart.tick_params(labelsize=11.6,pad=3)
    txt(345,12,'Mean saturation  '+f'{focus.s_mean:.3f}',12.8,sea,True)
    pp=masked_glcm(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),fg,1)
    ent=-np.sum(pp*np.log2(np.maximum(pp,1e-16)),axis=(1,2)).mean()
    assert np.isclose(ent,focus.glcm_entropy_d1)
    cm=LinearSegmentedColormap.from_list('cooccurrence',['#F2F0F7','#D3C8E2','#9A76AD','#493566','#201F4C'])
    mat=f.add_axes([480/W,24/H,86/W,86/H])
    mat.imshow(np.log10(np.maximum(pp.mean(0),1e-5)),vmin=-5,vmax=-1,origin='lower',interpolation='none',cmap=cm)
    mat.set_xticks([0,31]);mat.set_yticks([31]);mat.tick_params(labelsize=11,pad=2.3)
    txt(624,92,'Mean GLCM',12.5,navy,True)
    txt(624,74,'1-pixel step',12.2,navy)
    txt(624,44,'Mean entropy',12.5,navy)
    txt(624,25,f'{ent:.2f} bits',13.3,'#70528F',True)
    f.savefig(F/'Figure_01.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
    plt.close(f)
def comparison():
    sc=get('cross_splits')
    f,(a,b)=plt.subplots(2,1,figsize=(8.2,6.4),gridspec_kw={'height_ratios':[1.17,1]})
    f.subplots_adjust(hspace=.55,left=.20,right=.97,bottom=.11,top=.91)
    y=np.arange(5)[::-1]
    for j,(key,cc,marker) in enumerate([('Whole harvest',rust,'o'),('Matched random',sea,'D')]):
        values=[]
        for i,model in enumerate(models):
            xi=100*sc[(sc.model==model)&(sc.validation==key)].accuracy.to_numpy()
            x=xi.mean();values.append(x)
            yy=y[i]
            if not j:a.axhspan(yy-.45,yy+.45,color=('#F1F6F8' if i%2==0 else 'white'),zorder=-2)
            if j:a.plot([held[i],x],[yy,yy],lw=2.6,color='#C2D3D8',zorder=1)
            a.scatter(x,yy,s=71,marker=marker,color=cc,edgecolor='white',lw=.9,zorder=4)
            a.text(x+(.78 if j else -.78),yy,f'{x:.2f}',va='center',ha='left' if j else 'right',fontsize=12.5,color=cc,weight='bold')
        if not j:held=values
    a.set_ylim(-.5,4.5);a.set_xlim(64,98)
    a.set_yticks(y,['SVM (92)','SVM (68)','Random forest','Gradient boosting','ResNet + SVM'])
    a.set_xlabel('Mean accuracy (%)',labelpad=2);a.set_xticks(range(65,98,5))
    a.legend(handles=[dot(rust,'Whole harvests withheld'),dot(sea,'Matched random splits','D')],
             ncol=2,loc='lower center',bbox_to_anchor=(.48,1),fontsize=12,handletextpad=.25)
    t=sc.pivot(index=['validation','split'],columns='model',values='accuracy')
    v=100*(t.SVM92-t.SVM68)
    for i,(key,c) in enumerate([('Whole harvest',rust),('Matched random',sea)]):
        z=v.loc[key].sort_index().values
        x=np.arange(1,33)+(-.185 if not i else .185)
        b.bar(x,z,width=.33,color=c,alpha=.93,zorder=3)
    b.axhline(0,lw=.85,color=navy,zorder=4)
    b.axhspan(-4,0,fc='#FDF4F0',alpha=.65,zorder=-3)
    b.set_xlim(.35,32.65);b.set_ylim(-4,3.12)
    b.set_yticks([-4,-3,-2,-1,0,1,2,3]);b.grid(axis='y',color='#DFE7EB',lw=.55)
    b.set_xticks([1,4,8,12,16,20,24,28,32]);b.set_xlabel('Harvest configuration')
    b.set_ylabel('Change with texture\n(percentage points)')
    b.text(.01,1.07,'Mean change',transform=b.transAxes,fontsize=11.5,color=navy)
    b.text(.315,1.07,'−1.91  withheld',transform=b.transAxes,color=rust,weight='bold')
    b.text(.675,1.07,'+0.25  random',transform=b.transAxes,color=sea,weight='bold')
    finish(f,'Figure_18')
def qzdest():
    t=get('qz_destination_summary');t=t[t.model=='Combined']
    codes=['SHANXI QZ','SHANXI XY','NJFU 895','HENAN ZL']
    f,a=plt.subplots(figsize=(7.45,3.9))
    a.set_xlim(-.55,3.55);a.set_ylim(0,71);grid(a,'y')
    a.set_yticks([0,15,30,45,60])
    for j,(_,r) in enumerate(t.iterrows()):
        color=[marine,'#D16A47'][j]
        for i,k in enumerate(codes):
            x=i+(-.167 if not j else .167)
            lo,v,hi=[100*r[k+'_'+n]for n in ('min','mean','max')]
            gradbar(a,x,v,.30,color)
            a.vlines(x,lo,hi,color=navy,lw=.85,zorder=3)
            a.hlines([lo,hi],x-.034,x+.034,lw=.85,color=navy,zorder=4)
            a.text(x,hi+1.5,f'{v:.2f}',ha='center',color=color,weight='bold',fontsize=11.5)
    a.set_xticks(range(4),['QZ (correct)','SHANXI XY','NJFU 895','HENAN ZL'])
    a.set_xlabel('Predicted source');a.set_ylabel('Share of withheld images (%)')
    a.legend(handles=[dot(marine,'QZ-1  (178 images)','s'),dot(rust,'QZ-2  (200 images)','s')],ncol=2,
             loc='upper center',bbox_to_anchor=(.54,1.10))
    finish(f,'Figure_19')
def offline():
    t=get('offline_timing').query('run > 0')
    f,(a,b)=plt.subplots(1,2,figsize=(8.0,2.85),gridspec_kw={'width_ratios':[1.17,1]})
    f.subplots_adjust(wspace=.37)
    a.set_ylim(0,12900);a.set_xlim(.4,5.6)
    for j,(k,v) in enumerate(zip(t.run,t.images_min)):
        gradbar(a,k,v,.70,cmap(.45+.13*j))
        a.text(k,v+290,f'{v:,.0f}',ha='center',fontsize=10.1,weight='bold')
    grid(a,'y');a.set_xticks(range(1,6));a.set_yticks([0,4000,8000,12000])
    a.set_xlabel('Timed pass');a.set_ylabel('Images per minute')
    tab=pd.read_csv(S2/'segmentation/results/threshold_seed_comparisons.csv')
    for col,color,label,marker in [('delta_length_mm',marine,'Length','o'),('delta_width_mm',rust,'Width','s')]:
        v=tab.groupby('threshold')[col].apply(lambda x:x.abs().mean()*1000)
        v.loc[8]=0;v=v.sort_index()
        b.plot(v.index,v.values,color=color,lw=1.7,marker=marker,ms=6,mec='white',label=label)
    b.set_xticks([4,6,8,10,12]);b.set_xlabel('Segmentation threshold')
    b.set_ylabel('Absolute change (μm)');b.set_ylim(-.25,6.25)
    b.legend(fontsize=10.5,ncol=2,handlelength=1.2,loc='lower center',bbox_to_anchor=(.5,1))
    grid(b,'y');finish(f,'Figure_S1')
def hue():
    t=get('hue_summary')
    order=['HENAN ZL','HENAN ZL-1','HENAN ZL-2','LIAON LHY','LIAON MZHY','LIAON XQY','NJFU 895','SHANXI QZ','SHANXI XY']
    f,(a,b)=plt.subplots(1,2,figsize=(8.05,4.35),sharey=True)
    f.subplots_adjust(left=.19,right=.97,wspace=.21)
    ys=np.arange(9)[::-1]
    for i,(ax,name,title) in enumerate([(a,'h20_40','Hue 20–40°'),(b,'h40_60','Hue 40–60°')]):
        data=t.pivot(index='name',columns='mode',values=name).loc[order]*100
        col=[marine,'#B76031'][i]
        ax.axhspan(5.55,8.45,color='#F5F2EB',zorder=-4)
        ax.hlines(ys,0,data.weighted,lw=7,color=col,alpha=.23)
        ax.scatter(data.original,ys,s=54,edgecolor=navy,lw=1.1,facecolor='white',zorder=5)
        ax.scatter(data.weighted,ys,s=24,color=col,zorder=6)
        for y,v,v0 in zip(ys,data.weighted,data.original):
            ax.text(max(v,v0)+4,y,f'{v:.2f}',ha='left',va='center',fontsize=10.3,weight='bold',color=col)
        ax.set_xticks([0,25,50,75,100]);ax.set_yticks(ys,order)
        ax.set_xlim(-4,125);ax.set_ylim(-.58,8.52);grid(ax)
        ax.set_title(title,pad=8,color=col)
    f.text(.566,.005,'Mean share per image (%)',ha='center')
    f.legend(handles=[Line2D([],[],marker='o',mfc='white',mec=navy,ls='',label='Equal weight'),dot(marine,'Weighted, 20–40°'),dot('#B76031','Weighted, 40–60°')],ncol=3,loc='lower center',bbox_to_anchor=(.52,.966),handletextpad=.3,fontsize=10.8)
    finish(f,'Figure_S2')
def associations():
    t=get('spearman_by_harvest')
    batches=list(t.harvest.unique()); names=['Width and\narea','Width and\ncircularity','Value and\nsaturation','Value and\nentropy']
    x=np.column_stack([s.set_index('harvest').loc[batches,'rho'] for _,s in t.groupby(['x','y'],sort=False)])
    f,a=plt.subplots(figsize=(7.0,5.55))
    heat(a,x,batches,names,False,div,-1,1,11.2)
    a.hlines(.5,-.5,3.5,lw=4,color='white')
    a.get_yticklabels()[0].set_weight('bold')
    finish(f,'Figure_S3')
def icc():
    t=get('icc_intervals')
    labels=['Length','Width','Projected area','Circularity','Mean saturation','Mean value','GLCM contrast','Homogeneity','Entropy']
    f,a=plt.subplots(figsize=(7.85,4.65))
    a.set_xticks(np.arange(0,1,.2));a.set_xlim(-.02,1.07)
    a.set_ylim(-.62,8.62);grid(a)
    for i,r in t.iterrows():
        y=8-i
        if i%2==0:a.axhspan(y-.46,y+.46,fc='#F2F7F8',zorder=-3)
        a.plot([r.profile_low,r.profile_high],[y-.12]*2,lw=1.4,color=rust,marker='|',ms=6,label='Profile likelihood' if not i else '')
        a.plot([r.boot_low,r.boot_high],[y+.12]*2,lw=2.7,color=marine,solid_capstyle='round',label='Parametric bootstrap' if not i else '')
        a.scatter(r.ICC,y,s=47,color=navy,zorder=5,edgecolor='white',lw=.55)
        a.text(1.024,y,f'{r.ICC:.3f}',ha='right',va='center',fontweight='bold')
    a.set_yticks(range(8,-1,-1),labels)
    a.set_xlabel('Harvest intraclass correlation')
    a.legend(loc='lower center',bbox_to_anchor=(.48,1),ncol=2,fontsize=11.2)
    finish(f,'Figure_S4')
def screen():
    t=get('screen_results').dropna(subset=['pairs']).sort_values('threshold',ascending=False)
    co=get('screen_random_removals')
    f,ax=plt.subplots(figsize=(7.4,3.75))
    for j,r in t.reset_index(drop=True).iterrows():
        sel=co.loc[co.threshold==r.threshold,'accuracy']*100
        ax.scatter(j+np.linspace(-.17,.17,len(sel)),sel,s=17,alpha=.55,c=marine,label='Random removal (30 draws)' if j==0 else '')
        ax.scatter(j,r.accuracy*100,s=63,c=rust,marker='D',zorder=3,label='Similarity screen' if j==0 else '')
        ax.text(j,r.accuracy*100-.35,f'{r.accuracy*100:.2f}',ha='center',va='top',weight='bold',color=rust)
    ax.axhline(100*443/486,c=navy,lw=1,ls='--',label='Original')
    ax.set_xticks(range(4),[f'{r.threshold:.3f}\n{int(r.excluded_train)} removed' for r in t.itertuples()])
    ax.set_ylim(87.4,93.4);ax.set_ylabel('Test accuracy (%)')
    ax.set_xlabel('Cosine similarity threshold');grid(ax,'y')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=3,columnspacing=1.1,handlelength=1.4,fontsize=10.5)
    finish(f,'Figure_S5')
def seven():
    tab=pd.read_csv(S2/'classification/results/classifier_results.csv')
    v=get('vision_scores')
    z=['accuracy','macro_f1','balanced_accuracy']
    t=tab[tab.representation=='Combined'][['test_accuracy','test_macro_f1','test_balanced_accuracy']].values
    x=np.vstack([t,v[v.model=='ResNet18-SVM'][z],v[v.model=='ResNet18-linear'][z].mean()])*100
    f,axes=plt.subplots(1,3,figsize=(8.1,2.92),sharey=True)
    f.subplots_adjust(wspace=.12)
    for k,(a,n) in enumerate(zip(axes,['Accuracy','Macro-F1','Balanced accuracy'])):
        for i in range(5):
            p=x[i,k];c=[marine,sea,'#795D99'][k]
            a.hlines(4-i,85,p,color=c,lw=5,alpha=.2)
            a.scatter(p,4-i,c=c,s=44)
            a.text(p+.48,4-i,f'{p:.2f}',ha='left',va='center',color=c,weight='bold',fontsize=10.7)
        a.set_xlim(84.5,95.5);a.set_ylim(-.5,4.6);a.set_xticks([85,88,91,94])
        a.set_yticks(range(4,-1,-1),['SVM · 92','Random forest · 92','Boosting · 92','ResNet + SVM','ResNet + linear'])
        a.set_title(n,pad=7,fontsize=11.7)
        grid(a);a.set_xlabel('%',labelpad=0)
    finish(f,'Figure_14')
def harvest():
    t=get('held_recall').pivot(index='harvest',columns='model',values='mean')[models]*100
    f,a=plt.subplots(figsize=(8.15,5.3))
    for i,(name,vals) in enumerate(t.iterrows()):
        if 'QZ' in name:a.axhspan(9-i-.47,9-i+.47,fc='#FDF0E9',zorder=-3)
        a.hlines(9-i,vals.min(),vals.max(),color='#B7CED4',lw=2)
        for k,v in enumerate(vals):a.scatter(v,9-i+.075*(k-2),color=palette[k],s=40,marker=['o','D','s','^','v'][k],zorder=3,edgecolors='white',lw=.45)
        a.text(104,9-i,f'{vals.min():.1f}–{vals.max():.1f}',va='center',fontsize=10.5,ha='left')
    a.set_xlim(15,127);a.set_xticks([20,40,60,80,100]);a.set_ylim(-.62,9.62)
    a.set_yticks(range(9,-1,-1),t.index);grid(a)
    a.set_xlabel('Recall for each withheld harvest (%)')
    a.legend(handles=[dot(c,l,m) for c,l,m in zip(palette,['SVM 92','SVM 68','Forest','Boosting','ResNet + SVM'],['o','D','s','^','v'])],ncol=5,loc='lower center',bbox_to_anchor=(.42,1.025),handlelength=1.1,columnspacing=.8,handletextpad=.25,fontsize=10.6)
    finish(f,'Figure_S6')
def qz():
    t=get('qz_seed_frequencies')
    f,axs=plt.subplots(2,2,figsize=(7.8,5.65),sharey=True)
    f.subplots_adjust(wspace=.14,hspace=.36)
    for j,(b,z) in enumerate(t.groupby('batch')):
        for i,(col,title) in enumerate([('s_mean','Mean saturation'),('area_mm2','Projected area (mm²)')]):
            a=axs[i,j];color=marine if j==0 else sea
            a.scatter(z[col],z['SHANXI XY']*100,s=15,color=color,alpha=.40,edgecolors='none')
            med=z.groupby(pd.qcut(z[col],4),observed=True)[[col,'SHANXI XY']].mean()
            a.plot(med[col],100*med['SHANXI XY'],lw=1.45,marker='o',color=rust,mec='white',ms=6.5)
            rho=z[col].corr(z['SHANXI XY'],method='spearman')
            a.set_xlabel(title);grid(a,'y')
            a.set_ylim(-7,125);a.set_yticks([0,25,50,75,100])
            a.text(.04,.93,'ρ = '+f'{rho:.3f}'.replace('-','−'),va='top',transform=a.transAxes,weight='bold')
            if i==0:a.set_title(b);a.set_xlim(.06,.72)
            else:a.set_xlim(.82,3.48)
            if j==0:a.set_ylabel('Assigned to XY (%)')
    finish(f,'Figure_S7')
def examples():
    data=get('qz_seed_frequencies')
    f=plt.figure(figsize=(7.6,3.9))
    for i,(b,g) in enumerate(data.groupby('batch')):
        f.text(.0,.677-i*.41,b.replace(' ','\n',1),weight='bold',va='center',fontsize=11.2)
        for j in range(6):
            block=g[g['SHANXI QZ']>.5] if j<3 else g[g['SHANXI XY']>.5]
            order=block.sort_values(['s_mean','seed_id'])
            row=order.iloc[round((.25+.25*(j%3))*(len(order)-1))]
            sid=row.seed_id
            samples.append(dict(figure='S8',seed_id=sid,criterion='within-group saturation quartile, majority prediction'))
            left=.115+j*.142+(.029 if j>2 else 0)
            a=f.add_axes([left,.52-i*.41,.132,.33])
            seed(a,sid,True)
            f.text(left+.066,.473-i*.41,sid.rsplit('-',1)[-1],ha='center',fontsize=10.4)
    for x,l,c in [(.32,'Usually assigned to QZ',sea),(.78,'Usually assigned to XY',rust)]:
        f.text(x,.92,l,ha='center',fontsize=12.4,weight='bold',color=c)
    finish(f,'Figure_S8')


if __name__=='__main__':
    workflow();comparison();qzdest();offline();hue();associations();icc();screen();seven();harvest();qz();examples()
    save(pd.DataFrame(samples),'figure_image_ids.csv')
