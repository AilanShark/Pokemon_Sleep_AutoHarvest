"""當幀外觀分類。沿用經核對的 v29a 輪廓與姿態比對。所有座標均為傳入 BGR 的像素，右下界不含。
輸出只供辨識及佐證，沒有點擊、跨畫面歸屬或授權能力。
"""
import base64
import sleep_reference as reference
from functools import lru_cache

import cv2
import numpy as np

VERSION = 'fs-species-2'
GALLERY_SHA256 = reference.SHA256['gallery.json']
# 圖鑑主色轉實景的 BGR 通道倍率候選，另用當幀局部色點回估。
_GAINS = np.float32([[1, 1, 1], [.83, .87, .87], [.86, .9, .9], [.93, .91, .97],
                     [.71, .78, .93], [.98, .78, .76], [.74, .73, .74], [.8, .87, .98]])
# 具正面及轉向樣本的實景組，依該圖鑑多色及局部特徵核實。值為必要色組序號。
_LIVE = {'214': (0, 1), '254': (0, 1, 2), '389': (0, 1, 2), '697': (0, 1, 2, 5)}


@lru_cache(maxsize=1)
def _library():
    data = reference.pack()['gallery.json']
    rows = [dict(item) for item in data['rows']]
    groups = {}
    for r in rows:
        r['shape'] = np.unpackbits(np.frombuffer(base64.b64decode(r['silhouette']), np.uint8)).reshape(48, 48)
        r['colors'] = np.float32(r['palette'])
        groups.setdefault(r['species_id'], []).append(r)
    normal = {k: next(r for r in groups[k] if r['variant']=='normal' and r['form_id']=='standard') for k in _LIVE}
    probes = np.array([r['colors'][0] for r in rows], np.float32)[:,None,:] * _GAINS
    for sid,r in normal.items():
        # 實景主要色以已標記之來源影像核對，背景色不充當調色盤。
        calibrated=[]
        for obs in data['pose_evidence']:
            if obs['species_id'] != sid:
                continue
            choices = np.float32(obs['palette'])
            dist = np.linalg.norm(choices[:,None,:] - r['colors'][0] * _GAINS[1:4], axis=2)
            ii, jj = np.unravel_index(dist.argmin(), dist.shape)
            if dist[ii,jj] < 10:
                calibrated.append((choices[ii], obs['sha256']))
        r['live'] = calibrated
    return rows, groups, normal, probes.reshape(-1,3)


def _range(a, c, tol):
    return cv2.inRange(a, tuple((c-tol).astype(float).tolist()), tuple((c+tol).astype(float).tolist()))


def _colors(a, palette, tol):
    result = _range(a, palette[0], tol)
    for c in palette[1:]:
        cv2.bitwise_or(result, _range(a, c, tol), dst=result)
    return result


def _generic(small):
    """以整個站立圖庫的主色索引提出候選，不能以顏色直接定種。"""
    rows, groups, normal, probes = _library()
    b,g,r = cv2.split(small)
    keys = ((b.astype(np.int32)>>2)<<12) | ((g.astype(np.int32)>>2)<<6) | (r>>2)
    hist = np.bincount(keys.ravel(), minlength=262144)
    key = np.flatnonzero(hist >= 32)
    if not len(key):
        return
    modal = np.column_stack((key>>12,(key>>6)&63,key&63)).astype('float32')*4+1.5
    modal = modal[(np.ptp(modal,axis=1)>26) & (modal.max(axis=1)>95)]
    if not len(modal):
        return
    d, idx = cv2.batchDistance(modal, probes, cv2.CV_32F, normType=cv2.NORM_L2, K=5)
    cubes=hist.reshape(64,64,64)
    used = set()
    for i,j in zip(*np.where(d<=7.8)):
        ix, gain = divmod(int(idx[i,j]),len(_GAINS))
        row = rows[ix]
        sid = row['species_id']
        if (sid in normal and row['variant']=='normal') or ix in used or len(row['palette'])<3:
            continue
        model = row['colors'][:3] * _GAINS[gain]
        matched = np.linalg.norm(model[:,None,:]-modal,axis=2).min(axis=1)
        if sum(matched<9.0) < 2:
            continue
        used.add(ix)
        # The original full mask needs nine observations of EACH colour.
        # Reject impossible hypotheses on the histogram first, including
        # all edge buckets. This is a superset of the radius-10 BGR cube.
        bounds=np.clip(np.stack([(model-11)//4,(model+11)//4+1]),0,64).astype(int)
        if any(cubes[a:p,b:q,c:r].sum()<9 for (a,b,c),(p,q,r) in zip(*bounds)):
            continue
        yield row, _GAINS[gain], None


def _proposals(a, live, live_only=False):
    for sid, row in live.items():
        # 主色塊與次色須在同一連通身體上。不能用隊伍、位置、尺寸指定名稱。
        centers = np.array([v[0] for v in row['live']])
        lo, hi = centers.min(0)-7, centers.max(0)+7
        seed = cv2.inRange(a,tuple(lo.tolist()),tuple(hi.tolist()))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(seed)
        order=stats[1:,4].argsort()[::-1]+1
        for i in order:
            x,y,w,h,n=stats[i]
            if n<38 or max(w,h)<8:
                continue
            roi = a[y:y+h,x:x+w]
            samples = roi[labels[y:y+h,x:x+w]==i]
            mode = np.median(samples,axis=0)
            dist = np.linalg.norm(centers-mode,axis=1)
            if dist.min()>8:
                continue
            gain = np.divide(mode, row['colors'][0], out=np.ones(3), where=row['colors'][0]>15)
            if sid=='389':
                gain[2] = .97 if gain[0]>.9 else gain[1]
            yield row,gain,row['live'][int(dist.argmin())][1]
            break
    if not live_only:
        yield from _generic(a)


def _palette(row,gain,source):
    pal=row['colors']*gain
    if source and row['species_id']=='697':
        # 頭冠和腳爪的高飽和紅色在 BoxIcon 已飽和，不能再依線性外推。
        pal[[4,5],2]=min(254,255*gain[2]+15)
    return pal


def _shade(pal):
    # 明暗介面穿過身體時，同一角色可同時出現兩組色階。
    return pal*np.array([.81,.835,.882])


def _shade_support(a,pal,j,sid):
    if sid=='214' and j==1:
        # 暗部甲殼與夜間地板相近。只接受實測陰影通道轉換的窄色帶，
        # 避免地板把同一畫面的兩隻角色連成一片。
        return _range(a,pal[j]*np.array([.795,.825,.83]),3)
    return _range(a,_shade(pal[j]),7)


def _contours(a, row, gain, source):
    sid = row['species_id']
    pal = _palette(row,gain,source)
    req = _LIVE[sid] if source else (0,1,2)
    pieces = [_range(a,pal[j],10) for j in req]
    if source:
        for piece,j in zip(pieces,req):
            piece |= _shade_support(a,pal,j,sid)
    if any(cv2.countNonZero(q)<9 for q in pieces):
        return
    seed = pieces[0].copy()
    for item in pieces[1:]:
        seed |= item
    if source:
        if sid=='389':
            seed |= _colors(a,pal[[3,4,5]],9)
            seed |= _colors(a,_shade(pal[[3,5]]),8)
        if sid=='697':
            seed |= _colors(a,pal[[3,4,6]],9)
    else:
        if len(pal)>3:
            seed |= _colors(a,pal[3:7],10)
    # 只以閉運算找候選群組，不將補洞的像素計入原生量測。
    radius=9 if source and sid=='254' else 3
    close = cv2.morphologyEx(seed,cv2.MORPH_CLOSE,np.ones((3,radius),np.uint8))
    _,labels,stats,_ = cv2.connectedComponentsWithStats(close)
    for k,(x,y,w,h,n) in enumerate(stats[1:],1):
        if n<78 or min(w,h)<6 or max(w,h)>max(a.shape[:2])*.75 or w/h>3.6 or h/w>3.6:
            continue
        cut = (labels[y:y+h,x:x+w]==k).astype('uint8')
        counts = [cv2.countNonZero(cv2.bitwise_and(cut,q[y:y+h,x:x+w])) for q in pieces]
        if min(counts)<max(5,n*(.018 if source else .026)) or counts[0]<.065*n:
            continue
        if source:
            # 末端的白爪、背部的種子、甲殼與樹、頭冠與棘刺等獨立特徵。
            if sid=='214' and not (.15<counts[1]/counts[0]<1.1 and .39<w/h<2.65):
                continue
            if sid=='389' and not (.10<counts[1]/counts[0]<1.65):
                continue
        else:
            ratio=(w/h)/(row['body_xywh'][2]/row['body_xywh'][3])
            if not .65<ratio<1.52 or _shape(cut*255,row['shape'])<.51:
                continue
        yield tuple(map(int,(x,y,w,h))),counts


def _shape(mask, ref):
    tiny=(cv2.resize(mask,(48,48),interpolation=cv2.INTER_AREA)>127).astype('uint8')
    def iou(template):
        overlap=cv2.countNonZero(cv2.bitwise_and(tiny,template))
        return overlap/max(1,cv2.countNonZero(tiny)+cv2.countNonZero(template)-overlap)
    return max(iou(ref),iou(cv2.flip(ref,1)))


def _refine(frame,row,gain,source,box,step,expected_ppu):
    x,y,w,h=box
    pad=max(12,round(max(w,h)*step*.14))
    if source and row['species_id']=='214' and h*step < (2.7*expected_ppu if expected_ppu else 180):
        pad=max(pad,245)
    l,t=max(0,x*step-pad),max(0,y*step-pad)
    a=frame[t:(y+h)*step+pad,l:(x+w)*step+pad]
    pal=_palette(row,gain,source)
    sid=row['species_id']
    # 當前畫面的原生色彩交集，避免把投影內的遮擋物或地面算入面積。
    if source and sid=='214':
        # 白爪須與甲殼相連，不能把同色的 HUD 納入面積。
        raw=_colors(a,pal[[0,1,3,4,5,6,8,9]],9)
        raw |= _shade_support(a,pal,0,sid) | _shade_support(a,pal,1,sid)
        white=_range(a,pal[2],13) | _range(a,pal[7],9)
        _, lab, stats, _=cv2.connectedComponentsWithStats(white)
        ok=(stats[:,4]<w*h*step**2*.025)
        ok[0]=False
        raw[ok[lab]]=255
    elif source and sid=='697':
        # 白棘及雙腳的灰色明暗接近洞窟地面，僅接納窄色帶。
        raw=_colors(a,pal[[0,1,4,5]],9) | _colors(a,_shade(pal[[0,1,4,5]]),8)
        raw |= _colors(a,pal[[2,3,6]],8)
        # 陰影中的灰色腹部與放射狀地形光線不可區分，僅計有可靠色彩證據的白棘。
        raw |= _range(a,_shade(pal[2]),5)
        raw |= _colors(a,pal[[7,8]],3)
        claw=np.array([41,45,48]) if gain[0]<.90 else np.array([44,46,52])
        raw |= _range(a,claw,3)
    elif source and sid=='389':
        raw=_colors(a,pal[:9],9) | _colors(a,_shade(pal[[0,1,3,5,6]]),9)
        if cv2.countNonZero(_range(a,_shade(pal[0]),6))>w*h*step**2*.012:
            raw |= _colors(a,_shade(pal[[2,4]]),5)
    elif source and sid=='254':
        raw=_colors(a,pal[:9],10) | _colors(a,_shade(pal[:6]),8)
    else:
        raw=_colors(a,pal[:12],12)
    bridge=cv2.morphologyEx(raw,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    _, labels, stats, _=cv2.connectedComponentsWithStats(bridge)
    if len(stats)<2:
        return
    core=labels[y*step-t:(y+h)*step-t,x*step-l:(x+w)*step-l]
    hits=np.bincount(core.ravel(),minlength=len(stats))
    hits[0]=0
    k=hits.argmax()
    if hits[k]<.09*w*h*step**2:
        return
    mask=cv2.bitwise_and(raw,(labels==k).astype('uint8')*255)
    if source and sid=='254':
        # 尾葉可能被果實或 HUD 分離，僅接納同群組內有充足深綠葉片色的部分。
        for i,(px,py,pw,ph,size) in enumerate(stats[1:],1):
            if i==k or size<h*w*step**2*.012 or size>hits[k]*1.2:
                continue
            if not (x*step<=px+l+pw/2<(x+w)*step and y*step<=py+t+ph/2<(y+h)*step):
                continue
            part=cv2.bitwise_and(raw,(labels==i).astype('uint8')*255)
            if cv2.countNonZero(cv2.bitwise_and(part,_range(a,pal[1],9)))>size*.27:
                mask |= part
    split=False
    if source and sid=='214' and h*step < (2.7*expected_ppu if expected_ppu else 180):
        # 橫幅遮住腹部時僅對齊角、雙腳兩組可見像素。橫幅本身永不補入。
        xx,yy,ww,hh,area=map(int,stats[k])
        below=yy+hh
        band=a[below:below+165,max(0,xx-20):xx+ww+20]
        if band.size and np.max(np.mean(cv2.inRange(band,(193,191,155),(255,255,255))>0,axis=1))>.50:
            for i,(cx,cy,cw,ch,cnt) in enumerate(stats[1:],1):
                if (i!=k and 60<cy-below<165 and cnt>area*.20 and
                        abs(cx+cw*.5-xx-ww*.5)<ww*.26 and .65*ww<cw<2.7*ww):
                    part=cv2.bitwise_and(raw,(labels==i).astype('uint8')*255)
                    if cv2.countNonZero(cv2.bitwise_and(part,_range(a,pal[1],9)))>cnt*.12:
                        mask |= part
                        # 仍須在同一橫幅下緣找到左右對稱的藍色臂端。
                        parts=[]
                        for j,(px,py,pw,ph,size) in enumerate(stats[1:],1):
                            if j==i or abs(py-cy)>12 or not cnt*.045<size<cnt*.4:
                                continue
                            gap=abs(px+pw*.5-cx-cw*.5)
                            if not cw*.51<gap<cw*.93:
                                continue
                            z=cv2.bitwise_and(raw,(labels==j).astype('uint8')*255)
                            if cv2.countNonZero(cv2.bitwise_and(z,_range(a,pal[1],9)))>size*.09:
                                parts.append((int(px),z))
                        if len(parts)==2 and min(q[0] for q in parts)<cx and max(q[0] for q in parts)>cx+cw:
                            mask |= parts[0][1] | parts[1][1]
                        split=True
                        break
    bx,by,bw,bh=cv2.boundingRect(mask)
    if min(bw,bh)<20 or bw*bh<1800:
        return
    m=mask[by:by+bh,bx:bx+bw].copy()
    l,t=l+bx,t+by
    rect=(l,t,l+bw,t+bh)
    visible_rows=int(np.count_nonzero(np.any(m,axis=1))) if split else bh
    density=cv2.countNonZero(m)/(bw*visible_rows)
    if not .15<density<.94:
        return
    _,groups,_,_=_library()
    sim=_shape(m,row['shape'])
    if split:
        tiny=cv2.resize(m,(48,48),interpolation=cv2.INTER_AREA)>127
        visible=np.any(tiny,axis=1)
        sim=max(float((tiny[visible]&q[visible]).sum()/max(1,(tiny[visible]|q[visible]).sum()))
                for c in groups[sid] if c['variant']=='normal'
                for q in (c['shape'].astype(bool),np.fliplr(c['shape'].astype(bool))))
    form=None
    detail=None
    detail_horn=None
    if source and sid=='214' and .98<bw/bh<1.4:
        # 比對叉角、心形角所在區域，不能單憑軀幹、體色、大小分性別。
        tiny=cv2.resize(m,(48,48),interpolation=cv2.INTER_AREA)>127
        region=np.s_[:10,15:33]
        horn={}
        for choice in groups[sid]:
            if choice['variant']!='normal':
                continue
            q=choice['shape'][region].astype(bool)
            horn[choice['form_id']]=max(float((tiny[region]&z).sum()/max(1,(tiny[region]|z).sum()))
                                        for z in (q,np.fliplr(q)))
            sim=max(sim,_shape(m,choice['shape']))
        ranked=sorted(horn,key=horn.get,reverse=True)
        detail_horn=horn
        if sim>.64 and horn[ranked[0]]>.66 and horn[ranked[0]]-horn[ranked[1]]>.12 and t>2:
            form=ranked[0]
            detail='角部輪廓'
        else:
            detail='角部證據不足'
    if source:
        if sim<(.41 if split else .24):
            return
        # 轉向仍需檢查局部主色分布，排除單一純色塊或 UI。
        main=_range(a[by:by+bh,bx:bx+bw],pal[0],9) | _range(a[by:by+bh,bx:bx+bw],_shade(pal[0]),7)
        second=_range(a[by:by+bh,bx:bx+bw],pal[1],9) | _range(a[by:by+bh,bx:bx+bw],_shade(pal[1]),7)
        def centroid(q):
            moments=cv2.moments(cv2.bitwise_and(q,m),binaryImage=True)
            return moments['m10']/max(1,moments['m00'])/bw,moments['m01']/max(1,moments['m00'])/bh
        cx,cy=centroid(main)
        sx,sy=centroid(second)
        if sid=='214' and not (.14<cx<.86 and .08<cy<.76 and sy>cy-.1):
            return
        if sid=='254' and abs(cx-sx)<.055 and sim<.51:
            return
        if sid=='389' and not (.02<cy<.8):
            return
        if sid=='697' and not (.06<cx<.94 and .05<cy<.9):
            return
    else:
        # A sparse colour mask can match a similar evolution. Require
        # independent interior texture or an especially close contour.
        if sim<.82 or abs(np.log((bw/bh)/(row['body_xywh'][2]/row['body_xywh'][3])))>.31:
            return
    if len({q['form_id'] for q in groups[sid]})==1 and sim>.64:
        form=row['form_id']
        detail='單一建檔型態且輪廓一致'
    scale_ratio=None
    if (source and not expected_ppu and not split and sim < .55
            and row['width_u'] and row['height_u']):
        # An isolated claw or foot cannot support a whole actor. This
        # veto uses only a low physical bound, never a zoom estimate.
        import sleep_geometry as geo
        if (frame.shape[:2] == geo.WORK[::-1]
                and np.hypot(bw,bh) < .48*.66*geo.WORK[1]/36*np.hypot(row['width_u'],row['height_u'])):
            return
    if expected_ppu and row['width_u'] and row['height_u']:
        scale_ratio=float(np.hypot(bw,bh)/(np.hypot(row['width_u'],row['height_u'])*expected_ppu))
        if not .48<scale_ratio<1.6:
            return
    point_mask=m
    if source:
        # 內點限定具識別力的主色組，灰色陰影和近白刺不當作中心。
        primary=_colors(a[by:by+bh,bx:bx+bw],pal[:2],8)
        primary |= _colors(a[by:by+bh,bx:bx+bw],_shade(pal[:2]),6)
        point_mask=cv2.bitwise_and(m,primary)
        if not cv2.countNonZero(point_mask):
            return
    depth=cv2.distanceTransform(cv2.copyMakeBorder(point_mask,1,1,1,1,cv2.BORDER_CONSTANT,value=0),cv2.DIST_L2,3)
    _,_,_,(u,v)=cv2.minMaxLoc(depth)
    score=round(.6+.4*sim if source else sim,4)
    evidence=dict(source_image=row['source'],source_sha256=row['sha256'],pose_source_sha256=source,
                  silhouette_iou=round(sim,4),gain_bgr=np.round(gain,4).tolist(),form_basis=detail,horn_iou=detail_horn,
                  scale_ratio=scale_ratio,split_banner=split,pose='動態外觀' if sim<.64 else '近站立輪廓')
    if form and form!=row['form_id']:
        ref=next(q for q in groups[sid] if q['variant']==row['variant'] and q['form_id']==form)
        evidence.update(form_source=ref['source'],form_source_sha256=ref['sha256'])
    return dict(species_id=sid,name_zh=row['name_zh'],form_id=form,variant=None,status='confirmed',
                score=score,reason='實景多色、局部結構與輪廓' if source else '圖鑑多色、輪廓與比例',
                candidates=[dict(species_id=sid,name_zh=row['name_zh'],score=score)],
                evidence=evidence,data_version=GALLERY_SHA256,recognizer_version=VERSION,
                box=rect,mask_box=rect,mask=m,mask_status='visible_color_support',
                point=(int(l+u-1),int(t+v-1)))


FIELD_SHA256=reference.SHA256['field_poses.json']


@lru_cache(maxsize=1)
def _field_poses():
    poses=[dict(item) for item in reference.pack()['field_poses.json']]
    for p in poses:
        p['colors']=np.float32(p['palette'])
        p['patterns']=np.unpackbits(np.frombuffer(base64.b64decode(p['pattern']),np.uint8)).reshape(3,32,32)
    return poses


def _field_matches(bgr,small,step,ppu):
    """已核對的實景姿態。同時符合雙主色與輪廓，搜尋位置不依原圖座標。"""
    _,groups,_,_=_library()
    for p in _field_poses():
        pal=p['colors']
        tol=p['tolerance']
        primary=_range(small,pal[0],9 if tol==18 else 14)
        if cv2.countNonZero(primary)<12:
            continue
        secondary=_range(small,pal[1],14 if tol==18 else 19)
        if cv2.countNonZero(secondary)<4:
            continue
        pattern=p['patterns']
        id_=p['species_id']
        row=next(r for r in groups[id_] if r['variant']=='normal' and r['form_id']=='standard')
        l,t,r,b=p['box']
        base_w,base_h=r-l,b-t
        if ppu:
            base_w*=ppu/p['reference_ppu']
            base_h*=ppu/p['reference_ppu']
        _,_,stats,_=cv2.connectedComponentsWithStats(primary)
        px,py,pw,ph=cv2.boundingRect(pattern[1])
        tested=[]
        for xx,yy,ww,hh,n in sorted(stats[1:].tolist(),key=lambda a:-a[4])[:12]:
            if n<10 or min(ww,hh)<3 or n<.05*ww*hh:
                continue
            inferred=(ww*step*32/max(1,pw)+hh*step*32/max(1,ph))/(base_w+base_h)
            if not (.32<inferred<1.75 if ppu else .26<inferred<3.5):
                continue
            if any(abs(xx-x)<ww*.4 and abs(yy-y)<hh*.4 for x,y in tested):
                continue
            tested.append((xx,yy))
            scaling=1 if ppu else inferred
            sw,sh=round(base_w*scaling/step),round(base_h*scaling/step)
            cx=round(xx+ww/2+(16-px-pw/2)*sw/32)
            cy=round(yy+hh/2+(16-py-ph/2)*sh/32)
            x0,y0=max(0,cx-round(sw*.84)),max(0,cy-round(sh*.84))
            x1,y1=cx+round(sw*.84),cy+round(sh*.84)
            if min(sw,sh)<6 or x1<=x0 or y1<=y0:
                continue
            samples=small[y0:y1,x0:x1]
            if cv2.countNonZero(secondary[y0:y1,x0:x1])<3:
                continue
            body=_colors(samples,pal,tol)
            best=None
            for f in (.88,1.,1.13):
                w,h=round(sw*f),round(sh*f)
                if min(w,h)<5 or w>body.shape[1] or h>body.shape[0]:
                    continue
                for flip in (False,True):
                    masks=[cv2.resize(cv2.flip(q,1) if flip else q,(w,h),interpolation=cv2.INTER_NEAREST) for q in pattern]
                    corr=cv2.matchTemplate(body,masks[0],cv2.TM_CCORR_NORMED)
                    _,_,_,(x,y)=cv2.minMaxLoc(corr)
                    scores=[]
                    for a,q in zip((body,primary[y0:y1,x0:x1],secondary[y0:y1,x0:x1]),masks):
                        roi=a[y:y+h,x:x+w]
                        inter=cv2.countNonZero(cv2.bitwise_and(roi,q))
                        scores.append(inter/max(1,cv2.countNonZero(q)+cv2.countNonZero(roi)-inter))
                    score=.52*scores[0]+.29*scores[1]+.19*scores[2]
                    if best is None or score>best[0]:
                        best=score,scores,x,y,w,h,flip
            if best is None:
                continue
            score,scores,x,y,w,h,flip=best
            if score<.49 or scores[0]<.56 or scores[1]<.30 or scores[2]<.10:
                continue
            left,top=(x0+x)*step,(y0+y)*step
            patch=bgr[top:top+h*step,left:left+w*step]
            shape=cv2.resize(cv2.flip(pattern[0],1) if flip else pattern[0],(patch.shape[1],patch.shape[0]),interpolation=cv2.INTER_NEAREST)
            support=cv2.dilate(shape,np.ones((max(3,step*2+1),)*2,np.uint8))
            mask=cv2.bitwise_and(_colors(patch,pal,tol),support*255)
            bx,by,bw,bh=cv2.boundingRect(mask)
            if min(bw,bh)<20:
                continue
            core=cv2.bitwise_and(mask,_range(patch,pal[0],tol))
            depth=cv2.distanceTransform(cv2.copyMakeBorder(core,1,1,1,1,cv2.BORDER_CONSTANT,value=0),cv2.DIST_L2,3)
            _,deep,_,(dx,dy)=cv2.minMaxLoc(depth)
            if deep<3:
                continue
            box=(left+bx,top+by,left+bx+bw,top+by+bh)
            evidence=dict(source_image=row['source'],source_sha256=row['sha256'],pose_source_sha256=p['sha256'],
                          field_sha256=FIELD_SHA256,reference_box=p['box'],pose='實景參考姿態',flipped=flip,
                          silhouette_iou=round(scores[0],4),color_iou=[round(q,4) for q in scores[1:]])
            score=round(score,4)
            yield dict(species_id=id_,name_zh=row['name_zh'],form_id=None,variant=None,status='confirmed',
                       score=score,reason='實景姿態、雙色區域與輪廓相符',candidates=[dict(species_id=id_,name_zh=row['name_zh'],score=score)],
                       evidence=evidence,data_version=GALLERY_SHA256,recognizer_version=VERSION,
                       box=box,mask_box=box,mask=mask[by:by+bh,bx:bx+bw].copy(),
                       mask_status='visible_core_only' if id_=='742' else 'visible_color_support',point=(left+dx-1,top+dy-1))


@lru_cache(maxsize=1)
def _shape_bank():
    rows=_library()[0]
    return (np.stack([r['shape'] for r in rows]),
            np.array([r['body_xywh'][2]/r['body_xywh'][3] for r in rows]))


def _plain_ground(bgr,small,step,ppu):
    """大面積均勻地面的獨立前景。輪廓先找競爭物種，再核對實際內部色群。"""
    rows,groups,_,_=_library()
    edge=np.concatenate([small[0],small[-1],small[:,0],small[:,-1]])
    ground=np.median(edge,axis=0)
    if np.mean(np.max(np.abs(edge-ground),axis=1)<=5)<.7:
        return
    # 來源 Sprite 常見地影 RGBA=(71,71,71,145)。若陰影有色差，只保留可信前景。
    shadow=(ground*(255-145)+71*145)/255
    background=_range(small,ground,10)|_range(small,shadow,6)
    if cv2.countNonZero(background)<.48*background.size:
        return
    labels,ids,stats,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(~background,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)))
    bank,aspects=_shape_bank()
    for k in (stats[1:,4].argsort()[::-1]+1)[:8]:
        x,y,w,h,n=map(int,stats[k])
        if n<180 or min(w,h)<12 or n/(w*h)>.975 or n/(w*h)<.14:
            continue
        l,t=max(0,x*step-step),max(0,y*step-step)
        patch=bgr[t:(y+h+1)*step,l:(x+w+1)*step]
        mask=~(_range(patch,ground,10)|_range(patch,shadow,6))
        u,v,bw,bh=cv2.boundingRect(mask)
        if not bw*bh:
            continue
        mask=mask[v:v+bh,u:u+bw].copy()
        patch=patch[v:v+bh,u:u+bw]
        tiny=(cv2.resize(mask,(48,48),interpolation=cv2.INTER_AREA)>127).astype('uint8')
        shape_ids=np.flatnonzero(np.abs(np.log(aspects/(bw/bh)))<.18)
        if not len(shape_ids):
            continue
        shapes=bank[shape_ids]
        matches=np.maximum((shapes&tiny).sum(axis=(1,2)),(shapes&np.fliplr(tiny)).sum(axis=(1,2)))
        overlaps=matches/(shapes.sum(axis=(1,2))+tiny.sum()-matches)
        ranked=[]
        inside=patch[::max(1,bh//36),::max(1,bw//36)]
        valid=mask[::max(1,bh//36),::max(1,bw//36)]!=0
        pixels=inside[valid].astype('float32')
        for idx in overlaps.argsort()[::-1][:15]:
            sim=overlaps[idx]
            if sim<.76 or not len(pixels):
                break
            r=rows[shape_ids[idx]]
            if ppu and r['width_u'] and r['height_u']:
                ratio=np.hypot(bw,bh)/(np.hypot(r['width_u'],r['height_u'])*ppu)
                if not .60<ratio<1.44:
                    continue
            ds,indices=cv2.batchDistance(pixels,r['colors'],cv2.CV_32F,normType=cv2.NORM_L2,K=1)
            support=float(np.mean(ds<18))
            if support<.59 or len(np.unique(indices[ds<12]))<2:
                continue
            ranked.append((float(.66*sim+.34*support),r,float(sim),support))
        if not ranked:
            continue
        ranked.sort(key=lambda q:-q[0])
        score,r,sim,support=ranked[0]
        sid=r['species_id']
        rivals=[q for q in ranked if q[1]['species_id']!=sid]
        if score<.80 or (rivals and score-rivals[0][0]<.08):
            continue
        alternatives=[q for q in ranked if q[1]['form_id']!=r['form_id'] and q[1]['species_id']==sid]
        form=r['form_id'] if sim>.88 and (not alternatives or score-alternatives[0][0]>.065) else None
        if len({q['form_id'] for q in groups[sid]})>1:
            # Prove that discriminating structure is visible. Nearby forms
            # sharing the same silhouette and colour cues stay unresolved.
            form = None
            same = [q for q in groups[sid] if q['form_id']!=r['form_id'] and q['variant']==r['variant']]
            mask_fit = _shape(mask,r['shape'])
            gap = mask_fit-max((_shape(mask,q['shape']) for q in same),default=1.)
            if sim>.91 and support>.82 and gap>.08 and not any(score-v[0]<.06 for v in alternatives):
                form=r['form_id']
            if sid=='214' and sim>.87 and support>.79:
                local=tiny[:10,15:33]
                def horn_iou(q):
                    m=q['shape'][:10,15:33]
                    return max(float(np.sum(local&s)/max(1,np.sum(local|s)))for s in (m,np.fliplr(m)))
                horns={q['form_id']:horn_iou(q) for q in groups[sid] if q['variant']==r['variant']}
                a,b=sorted(horns,key=horns.get,reverse=True)[:2]
                if horns[a]>.72 and horns[a]-horns[b]>.14:
                    form=a
        other=[q for q in groups[sid] if q['variant']!=r['variant'] and q['form_id']==r['form_id']]
        variant=None
        if other and sim>.89 and support>.82 and (form or len({q['form_id']for q in groups[sid]})==1):
            other_support=max(float(np.mean(cv2.batchDistance(pixels,q['colors'],cv2.CV_32F,
                                                normType=cv2.NORM_L2,K=1)[0]<18)) for q in other)
            if support-other_support>.32:
                variant=r['variant']
        depth=cv2.distanceTransform(cv2.copyMakeBorder(mask,1,1,1,1,cv2.BORDER_CONSTANT,value=0),cv2.DIST_L2,3)
        _,deep,_,(dx,dy)=cv2.minMaxLoc(depth)
        if deep<4:
            continue
        rect=(l+u,t+v,l+u+bw,t+v+bh)
        evidence=dict(source_image=r['source'],source_sha256=r['sha256'],pose_source_sha256=None,
                      pose='近站立輪廓',silhouette_iou=round(sim,4),color_support=round(support,4),
                      background_bgr=ground.tolist())
        yield dict(species_id=sid,name_zh=r['name_zh'],form_id=form,variant=variant,status='confirmed',
                   score=round(score,4),reason='均勻地面獨立前景、雙向輪廓及身體色群',
                   candidates=[dict(species_id=q[1]['species_id'],name_zh=q[1]['name_zh'],score=round(q[0],4)) for q in ranked[:4]],
                   evidence=evidence,data_version=GALLERY_SHA256,recognizer_version=VERSION,
                   box=rect,mask_box=rect,mask=mask,mask_status='visible_foreground_estimate',
                   point=(l+u+dx-1,t+v+dy-1))


def _unknown(box,reason,point=None,candidates=None):
    return dict(species_id=None,name_zh=None,form_id=None,variant=None,status='unknown',score=None,
                reason=reason,candidates=candidates or [],evidence={},data_version=GALLERY_SHA256,
                recognizer_version=VERSION,box=box,mask_box=None,mask=None,mask_status='unavailable',point=point)


def detect(bgr,*,expected_ppu=None,live_only=False):
    """找出獨立的可見身體，不需氣泡。回傳的 point 不是安全點。"""
    _,_,normal,_=_library()
    step=max(2,min(6,round(max(bgr.shape[:2])/620)))
    small=np.ascontiguousarray(bgr[::step,::step])
    hits=[]
    for row,gain,source in _proposals(small,normal,live_only):
        for box,counts in _contours(small,row,gain,source):
            hit=_refine(bgr,row,gain,source,box,step,expected_ppu)
            if hit:
                hit['evidence']['color_samples']=counts
                hits.append(hit)
    if not live_only:
        hits.extend(_field_matches(bgr,small,step,expected_ppu))
        hits.extend(_plain_ground(bgr,small,step,expected_ppu))
    result=[]
    for h in sorted(hits,key=lambda v:v['score'],reverse=True):
        l,t,r,b=h['box']
        for q in result:
            x,y,u,v=q['box']
            overlap=max(0,min(r,u)-max(l,x))*max(0,min(b,v)-max(t,y))
            if overlap<.55*min((r-l)*(b-t),(u-x)*(v-y)):
                continue
            # 外框相交不代表同一目標，以當幀可見身體交集決定是否合併。
            left,top,right,bottom=max(l,x),max(t,y),min(r,u),min(b,v)
            hm=h['mask'][top-t:bottom-t,left-l:right-l]
            qm=q['mask'][top-y:bottom-y,left-x:right-x]
            support=cv2.countNonZero(cv2.bitwise_and(hm,qm))
            if support<.20*min(cv2.countNonZero(h['mask']),cv2.countNonZero(q['mask'])):
                continue
            if h['species_id']!=q['species_id']:
                q['candidates'].extend(h['candidates'])
                if q['score']-h['score']<.075:
                    q.update(status='unknown',species_id=None,name_zh=None,form_id=None,variant=None,reason='近似物種無法排除')
            break
        else:
            result.append(h)
    return result


def _colour_rivals(data,mask,base,sid,gain,*,top_cut=False):
    rows=_library()[0]
    bank,aspects=_shape_bank()
    if top_cut:
        # Compare the bottom portion of every pose using its own aspect.
        # No inferred row is counted in the visible body.
        h,w=mask.shape
        shown=np.clip(np.rint(48*h/w*aspects).astype(int),30,48)
        idx=48-shown[:,None]+np.arange(48)[None,:]*shown[:,None]//48
        bank=bank[np.arange(len(rows))[:,None],idx,:]
    tiny=(cv2.resize(mask,(48,48),interpolation=cv2.INTER_AREA)>127).astype(np.uint8)
    match=np.maximum((bank&tiny).sum(axis=(1,2)),(bank&np.fliplr(tiny)).sum(axis=(1,2)))
    sim=match/np.maximum(1,bank.sum(axis=(1,2))+tiny.sum()-match)
    h,w=mask.shape
    stride=max(2,min(w,h)//18)
    patch=data[::stride,::stride]
    pixels=patch[mask[::stride,::stride]!=0].astype(np.float32)
    if len(pixels)<32:
        return
    pixels,counts=np.unique(pixels,axis=0,return_counts=True)
    denominator=int(counts.sum())
    def fit(row):
        pal=row["colors"][:10]*gain
        colours=np.concatenate((pal,_shade(pal))).astype(np.float32)
        dist=cv2.batchDistance(pixels,colours,cv2.CV_32F,normType=cv2.NORM_L2,K=1)[0]
        return int(counts[dist.ravel()<=22.].sum())/denominator
    support=fit(base)
    shape=float(sim[next(i for i,r in enumerate(rows) if r is base)])
    score=.55*shape+.45*support
    # Even perfect colour agreement cannot surpass this bound.
    rival=0.
    other=None
    upper=0.
    for rank,j in enumerate(np.argsort(-sim)):
        if rank>=10 and .55*sim[j]+.45<max(rival,score-.13):
            # The bound covers all remaining variants, even with a perfect
            # palette. The logged margin is deliberately conservative.
            upper=float(.55*sim[j]+.45)
            break
        row=rows[j]
        if row["species_id"]==sid:
            continue
        value=.55*float(sim[j])+.45*fit(row)
        if value>rival:
            other=row["species_id"]
            rival=value
    return tuple(round(v,4)for v in (support,score,score-max(rival,upper)))+(other,round(shape,4))


def _dusk_details(data,mask,sid):
    h,w=mask.shape
    xx=np.arange(w)[None,:]/w
    yy=np.arange(h)[:,None]/h
    b,g,r=[a.astype(np.int16) for a in cv2.split(data)]
    area=cv2.countNonZero(mask)
    def fraction(test):
        return round(float(np.count_nonzero((mask>0)&test))/max(1,area),4)
    if sid=="389":
        canopy=fraction((g>r+118)&(b<90)&(g>b+80)&(yy<.50))
        ivory=(b>178)&(g>196)&(r>202)
        shaded=(abs(b-160)<6)&(abs(g-178)<6)&(abs(r-190)<6)
        rim=fraction((ivory|shaded)&(yy>.31))
        foot=(r>180)&(g>108)&(g<160)&(b<100)&(yy>.57)
        left,right=fraction(foot&(xx<.46)),fraction(foot&(xx>.54))
        if .18<canopy<.62 and .07<rim<.39 and min(left,right)>.014:
            return dict(canopy=canopy,shell_rim=rim,feet=[left,right])
    if sid=="697":
        spikes=fraction((b>178)&(g>197)&(r>210)&(yy<.75))
        crest=fraction((r>218)&(g>126)&(b<125)&(yy<.60))
        chest=(r-b>68)&(g<108)&(b<100)&(yy>.3)
        left,right=fraction(chest&(xx<.46)),fraction(chest&(xx>.54))
        if .058<spikes<.48 and .035<crest<.35 and min(left,right)>.06:
            return dict(spikes=spikes,crest=crest,torso=[left,right])


def warm_field(image,known,ppu):
    """Supplementary appearance only. Reuse the original silhouette checks."""
    import sleep_geometry as geo
    if image.shape[:2]!=geo.WORK[::-1]:
        return []
    step=3
    sample=np.ascontiguousarray(image[::step,::step])
    found=[]
    calibration=reference.pack()["gallery.json"]["edge_evidence"]["dusk"]
    source=calibration["source"]
    for sid,(gains,mode) in calibration["gains"].items():
        # Demand a localized cluster, not just a global warm cast.
        seeds=_range(sample,np.float32(mode),4)
        if cv2.countNonZero(seeds)<38:
            continue
        stats=cv2.connectedComponentsWithStats(seeds)[2]
        if len(stats)<2 or max(stats[1:,4])<30:
            continue
        row=_library()[2][sid]
        gain=np.float32(gains)
        if sid=="389" and cv2.countNonZero(_range(sample,np.float32([160,178,190]),4))>42:
            # Mixed shade on the shell rim. Keep the seed and full-body
            # tests, including the unshaded canopy and paired legs.
            gain=np.float32([.77,.865,.91])
        for box,counts in _contours(sample,row,gain,source):
            hit=_refine(image,row,gain,source,box,step,ppu)
            if not hit:
                continue
            x,y,u,v=hit['box']
            w,h=u-x,v-y
            if min(w,h)<68:
                continue
            if not (.54<w/h<1.03 if sid=="389" else .66<w/h<1.47):
                continue
            if any(max(0,min(u,r)-max(x,l))*max(0,min(v,b)-max(y,t))>.20*min(w*h,(r-l)*(b-t))
                   for l,t,r,b in (z["box"] for z in [*known,*found])):
                continue
            mask=hit['mask']
            size=cv2.countNonZero(mask)
            for rect in geo.HUD_NATIVE:
                l,t,r,b=geo.work_box(rect)
                cv2.rectangle(mask,(l-x,t-y),(r-x,b-y),0,-1)
            area=cv2.countNonZero(mask)
            cx,cy=hit["point"]
            if (area<.94*size or not mask[cy-y,cx-x] or
                    cv2.boundingRect(mask)!=(0,0,w,h)):
                continue
            core=_range(image[y:v,x:u],np.float32(mode),5)
            if cv2.countNonZero(core&mask)<.06*area:
                continue
            data=image[y:v,x:u]
            details=_dusk_details(data,mask,sid)
            if not details:
                continue
            top_cut=sid=="389" and y<=1 and .85<h/w<1.23
            contest=_colour_rivals(data,mask,row,sid,gain,top_cut=top_cut)
            if not contest:
                continue
            support,score,margin,other,shape=contest
            if (shape<(.67 if sid=="389" else .62) or support<.87 or
                    margin<.065 or score<.77 or not other):
                continue
            hit.update(reason="暖光下多組局部顏色、特徵位置、輪廓及其他物種比對一致",
                       score=score,form_id=None,variant=None)
            hit["candidates"][0]["score"]=score
            hit["evidence"].update(shape_constraint="warm_colour_groups",display_only=True,
                                   local=details,form_basis=None,partial_hud=area<size or top_cut,top_cut=top_cut,
                                   silhouette_iou=round(shape,4),color_samples=counts,
                                   alternative=other,body_palette=support,margin=margin,margin_lower_bound=True)
            found.append(hit)
    return found


def _recover_single_light(image,known,ppu):
    """Replace a lone weak cranial patch only on shared foreground evidence."""
    row=_library()[2]["697"]
    weak=[j for j,r in enumerate(known)
          if r.get("species_id")=="697" and r.get("status")=="confirmed"
          and not r.get("form_id") and not r.get("variant")
          and r["evidence"].get("source_sha256")==row["sha256"]
          and r["evidence"].get("silhouette_iou",1.)<.52
          and r["mask_status"]=="visible_color_support"]
    if not weak:
        return known
    result=list(known)
    sample=np.ascontiguousarray(image[::3,::3])
    for mode,source in row["live"]:
        if cv2.countNonZero(_range(sample,mode,4))<35:
            continue
        gain=mode/row["colors"][0]
        for box,counts in _contours(sample,row,gain,source):
            hit=_refine(image,row,gain,source,box,3,ppu)
            if not hit or hit["evidence"]["silhouette_iou"]<.71:
                continue
            x,y,u,v=hit["box"]
            # Must describe exactly one body, never a merge of two actors.
            overlaps=[]
            for k,before in enumerate(result):
                l,t,r,b=before["box"]
                a,c,z,h=max(x,l),max(y,t),min(u,r),min(v,b)
                if z<=a or h<=c:
                    continue
                if (z-a)*(h-c)>.11*min((r-l)*(b-t),(u-x)*(v-y)):
                    overlaps.append(k)
            if len(overlaps)!=1 or overlaps[0] not in weak:
                continue
            k=overlaps[0]
            before=result[k]
            l,t,r,b=before["box"]
            a,c,z,h=max(x,l),max(y,t),min(u,r),min(v,b)
            match=cv2.countNonZero(hit['mask'][c-y:h-y,a-x:z-x]&before['mask'][c-t:h-t,a-l:z-l])
            n=cv2.countNonZero(before['mask'])
            if n<max(140,.05*(r-l)*(b-t)) or match<.73*n or cv2.countNonZero(hit['mask'])<1.8*n:
                continue
            patch=image[y:v,x:u]
            colors=_colour_rivals(patch,hit['mask'],row,"697",gain)
            if not colors:
                continue
            palette,score,margin,rival,_=colors
            if palette<.90 or margin<.065 or not rival:
                continue
            details=_dusk_details(patch,hit['mask'],"697")
            if not details:
                continue
            hit["evidence"].update(shared_fragment_box=list(before["box"]),display_only=True,
                                   shape_constraint="same_field_palette",body_palette=palette,
                                   margin=margin,margin_lower_bound=True,alternative=rival,
                                   color_samples=counts,local=details,form_basis=None)
            hit.update(form_id=None,score=score,reason="同一可見頭部與完整輪廓、近似物種及第二組實景色樣核對")
            hit["candidates"][0]["score"]=score
            result[k]=hit
            weak.remove(k)
    return result



def _single_shell(image,known):
    """Join two pieces only when one continuous shell bridges the two masks."""
    candidates=[i for i,r in enumerate(known) if r['species_id']=='389']
    if len(candidates)!=2:
        return known
    i,j=sorted(candidates,key=lambda k:known[k]['box'][1])
    upper,lower=known[i],known[j]
    if any(h.get("status")!="confirmed" or h.get("form_id") or h.get("variant")
           or h["mask_status"]!="visible_color_support"
           or h["evidence"].get("shape_constraint") for h in (upper,lower)):
        return known
    a,b=upper["evidence"],lower["evidence"]
    if (not a.get("pose_source_sha256") or not a.get("source_sha256")
            or any(a.get(k)!=b.get(k) for k in ("pose_source_sha256","source_sha256","gain_bgr"))
            or not .45<a.get("silhouette_iou",0)<.64 or b.get("silhouette_iou",1.)>.46):
        return known
    l,t,r,z=upper["box"]
    x,y,u,v=lower["box"]
    w,h=max(r,u)-min(x,l),v-t
    if (not .8<w/max(1,h)<1.5 or not .58<(z-t)/h<.82 or not .22<(v-y)/h<.45
            or (u-x)<2*(v-y) or not -.10<(y-z)/h<.05
            or min(u,r)-max(x,l)<.54*w or min(w,h)<110):
        return known
    start=min(x,l)
    piece=image[t:v,start:start+w]
    if piece.shape[:2]!=(h,w):
        return known
    import sleep_geometry as geo
    visible=np.ones((h,w),np.uint8)
    for rect in geo.HUD_NATIVE:
        x0,y0,x1,y1=geo.work_box(rect)
        cv2.rectangle(visible,(x0-start,y0-t),(x1-start,y1-t),0,-1)
    blue,green,red=[ch.astype(np.int16) for ch in cv2.split(piece)]
    yy=np.arange(h)[:,None]/h
    xx=np.arange(w)[None,:]/w
    rim=((abs(red-blue)<19)&(abs(green-blue)<18)&(blue>163)&(blue<235)
         &(yy>.36)&(yy<.81))&visible
    _,labels,stats,_=cv2.connectedComponentsWithStats(rim)
    spans=[k for k,(_,_,sw,sh,n) in enumerate(stats.tolist())
           if k and sw>.57*w and .10*h<sh<.58*h and n>.022*w*h]
    if len(spans)!=1:
        return known
    bridge=(labels==spans[0]).astype(np.uint8)
    touch=cv2.dilate(bridge,np.ones((9,9),np.uint8))
    whole=bridge.copy()
    for old in (upper,lower):
        x0,y0,x1,y1=old["box"]
        sl=np.s_[y0-t:y1-t,x0-start:x1-start]
        m=(old["mask"]!=0).astype(np.uint8)&visible[sl]
        n=cv2.countNonZero(m)
        if n<.045*w*h or cv2.countNonZero(m&touch[sl])<.009*n:
            return known
        whole[sl]|=m
    canopy=(green>110)&(green-blue>58)&(green-red>99)&(red<23)
    legs=(red-blue>90)&(green-blue>40)&(red-green>52)&(red>180)
    def part(bit):
        return np.count_nonzero(bit&(whole>0))
    if (part(canopy&(yy<.51))<.11*w*h or part(canopy&(yy>.82))>.05*w*h
            or min(part(legs&(yy>.75)&side)for side in (xx<.45,xx>.54))<.009*w*h):
        return known
    # Re-measure visible foliage and ochre trunk within the connected shell.
    # Closing is used only as a proximity filter, never as foreground.
    bark=(red-blue>81)&(red-green>47)&(green-blue>26)&(red>=132)&(green<160)&(blue<110)
    witness=(canopy|(bark&(yy>.28)&(yy<.84)))&visible
    whole|=witness&cv2.dilate(whole,np.ones((21,21),np.uint8))
    linked=cv2.dilate(whole,np.ones((5,5),np.uint8))
    if max(cv2.connectedComponentsWithStats(linked)[2][1:,4])<.94*cv2.countNonZero(linked):
        return known
    row=_library()[2]["389"]
    foreground=whole*255
    contest=_colour_rivals(piece,foreground,row,"389",np.float32(a['gain_bgr']))
    if not contest:
        return known
    palette,score,margin,rival,shape=contest
    if palette<.8 or score<.72 or margin<.06 or shape<.57:
        return known
    box=(start,t,start+w,v)
    cx,cy=upper["point"]
    if not foreground[cy-t,cx-start]:
        return known
    proof=dict(a,display_only=True,shape_constraint="joined_shell",silhouette_iou=shape,
               body_palette=palette,margin=margin,margin_lower_bound=True,alternative=rival,
               component_boxes=[list(upper["box"]),list(lower["box"])],
               visible_rim=cv2.countNonZero(bridge),pose="turn")
    merged=dict(upper,evidence=proof,mask=foreground,box=box,mask_box=box,score=score,
                candidates=[dict(species_id="389",name_zh=upper['name_zh'],score=score)],
                reason="同一連續甲殼邊緣接合可見樹冠與雙足，僅記一隻")
    return [merged if k==i else actor for k,actor in enumerate(known) if k!=j]
