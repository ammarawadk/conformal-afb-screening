# Paper 4: full analysis record, exported from the notebook (code cells in run order).
# Paths: /mnt/user-data/folders/paper4 = the project root (D:/ammar/paper4 on the author's machine).

# %% [cell 1]
import os, collections
import numpy as np
from PIL import Image
base = r"D:\ammar\paper4\dataset"
res = []
for split in ["train","val","test"]:
    d = os.path.join(base,"images",split)
    by = collections.defaultdict(list)
    for f in os.listdir(d): by[os.path.splitext(f)[0]].append(f)
    for stem, fs in by.items():
        if len(fs) == 2:
            a = np.asarray(Image.open(os.path.join(d, stem+".jpg")).convert("RGB"), dtype=np.int16)
            b = np.asarray(Image.open(os.path.join(d, stem+".png")).convert("RGB"), dtype=np.int16)
            mad = float(np.abs(a-b).mean()) if a.shape == b.shape else None
            res.append((split, stem, a.shape, b.shape, mad))
print("pairs:", len(res), "| shape mismatches:", sum(r[2]!=r[3] for r in res))
mads = [r[4] for r in res if r[4] is not None]
if mads: print("mean abs pixel diff jpg vs png: min %.2f median %.2f max %.2f" % (min(mads), sorted(mads)[len(mads)//2], max(mads)))
print("examples:", res[:3])
sz = collections.Counter()
for split in ["train","val","test"]:
    d = os.path.join(base,"images",split)
    for f in os.listdir(d):
        sz[(os.path.splitext(f)[1], Image.open(os.path.join(d,f)).size)] += 1
print("sizes by ext:", sz.most_common(8))


# %% [cell 2]
import os
for p in ["/mnt/user-data", "/mnt/user-data/folders", "/mnt", os.getcwd(), "project"]:
    try: print(p, "->", os.listdir(p)[:20])
    except Exception as e: print(p, "!", e)


# %% [cell 3]
import os
for dp, dn, fn in os.walk("/mnt/user-data"):
    print(dp, len(fn), dn[:10])
    if dp.count("/") > 5: break


# %% [cell 4]
import os
p = "/mnt/user-data/folders"
print(os.listdir(p) if os.path.exists(p) else "not mounted yet")
for d in (os.listdir(p) if os.path.exists(p) else []):
    print(d, os.listdir(os.path.join(p,d))[:10])


# %% [cell 5]
import os, collections
import numpy as np
from PIL import Image
base = "/mnt/user-data/folders/paper4/dataset"
print(os.listdir(base))
res = []
for split in ["train","val","test"]:
    d = os.path.join(base,"images",split)
    by = collections.defaultdict(list)
    for f in os.listdir(d): by[os.path.splitext(f)[0]].append(f)
    for stem, fs in by.items():
        if len(fs) == 2:
            a = np.asarray(Image.open(os.path.join(d, stem+".jpg")).convert("RGB"), dtype=np.int16)
            b = np.asarray(Image.open(os.path.join(d, stem+".png")).convert("RGB"), dtype=np.int16)
            mad = float(np.abs(a-b).mean()) if a.shape == b.shape else None
            res.append((split, stem, a.shape, b.shape, mad))
print("pairs:", len(res), "| shape mismatches:", sum(r[2]!=r[3] for r in res))
mads = [r[4] for r in res if r[4] is not None]
if mads: print("mean abs pixel diff jpg vs png: min %.2f median %.2f max %.2f" % (min(mads), sorted(mads)[len(mads)//2], max(mads)))
print("examples:", res[:3])
sz = collections.Counter()
for split in ["train","val","test"]:
    d = os.path.join(base,"images",split)
    for f in os.listdir(d): sz[(os.path.splitext(f)[1], Image.open(os.path.join(d,f)).size)] += 1
print("sizes by ext:", sz.most_common(8))


# %% [cell 6]
import os, csv, collections
import numpy as np
from PIL import Image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
base = "/mnt/user-data/folders/paper4/dataset"
cam = {}
with open(os.path.join(base,"metadata.csv")) as f:
    for r in csv.DictReader(f): cam[os.path.splitext(r["Image_ID"])[0]] = (r["Camera_System"], r["Background_Color"])
dups, sizes = [], collections.Counter()
for split in ["train","val","test"]:
    d = os.path.join(base,"images",split)
    by = collections.defaultdict(list)
    for f in os.listdir(d): by[os.path.splitext(f)[0]].append(f)
    for stem, fs in by.items():
        if len(fs)==2: dups.append((split, stem))
        if stem.endswith(""):
            jpg = [f for f in fs if f.endswith(".jpg")]
            if jpg: sizes[(Image.open(os.path.join(d,jpg[0])).size, cam[stem][0])] += 1
print("duplicate stems by camera:", collections.Counter(cam[s][0] for _,s in dups))
print("jpg size x camera:", sizes.most_common())
def boxes(split, stem):
    return [list(map(float,l.split()[1:])) for l in open(os.path.join(base,"labels",split,stem+".txt")).read().splitlines() if l.strip()]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for col, (split, stem) in enumerate(dups[:3]):
    for row, ext in enumerate([".jpg", ".png"]):
        im = Image.open(os.path.join(base,"images",split,stem+ext)).convert("RGB"); W,H = im.size
        ax = axes[row, col]; ax.imshow(im)
        for cx,cy,w,h in boxes(split, stem):
            ax.add_patch(plt.Rectangle(((cx-w/2)*W,(cy-h/2)*H), w*W, h*H, fill=False, ec="lime", lw=1.2))
        ax.set_title(f"{stem}{ext} {W}x{H} ({cam[stem][0]})", fontsize=9); ax.axis("off")
fig.tight_layout()
fig.savefig("/mnt/user-data/folders/paper4/check_dup_overlay.png", dpi=110)
plt.close(fig)


# %% [cell 7]
import os, csv, shutil, collections, re
from PIL import Image
src = "/mnt/user-data/folders/paper4/dataset"
dst = "/mnt/user-data/folders/paper4/data_clean"
meta = {}
with open(os.path.join(src,"metadata.csv")) as f:
    for r in csv.DictReader(f): meta[os.path.splitext(r["Image_ID"])[0]] = r
rows, fixed, png_moved = [], [], 0
for split in ["train","val","test"]:
    for sub in ["images","labels"]: os.makedirs(os.path.join(dst,"mendeley",sub,split), exist_ok=True)
    os.makedirs(os.path.join(dst,"mendeley_png_unlabelled",split), exist_ok=True)
    for f in sorted(os.listdir(os.path.join(src,"images",split))):
        stem, ext = os.path.splitext(f)
        if ext.lower()==".png":
            shutil.copy2(os.path.join(src,"images",split,f), os.path.join(dst,"mendeley_png_unlabelled",split,f)); png_moved += 1; continue
        shutil.copy2(os.path.join(src,"images",split,f), os.path.join(dst,"mendeley","images",split,f))
        lines = [l.split() for l in open(os.path.join(src,"labels",split,stem+".txt")).read().splitlines() if l.strip()]
        if any(l[0]!="0" for l in lines): fixed.append(stem)
        lines = [["0"]+l[1:] for l in lines]
        with open(os.path.join(dst,"mendeley","labels",split,stem+".txt"),"w") as g:
            g.write("\n".join(" ".join(l) for l in lines)+("\n" if lines else ""))
        W,H = Image.open(os.path.join(src,"images",split,f)).size
        m = meta[stem]
        rows.append(dict(image_id=stem, source="mendeley", split=split, device=m["Camera_System"], background=m["Background_Color"],
                         category="", n_bacilli=len(lines), label_type="boxes", width=W, height=H,
                         path=f"mendeley/images/{split}/{f}"))
z = os.path.join(src,"ZNSMiDB (2)")
for d in sorted(os.listdir(z)):
    p = os.path.join(z,d)
    if not os.path.isdir(p): continue
    mic = re.search(r"Microscope-(\d)", d); cat = d.split("_Microscope")[0].replace("_Seg","")
    for f in sorted(os.listdir(p)):
        if not f.lower().endswith((".jpg",".bmp")): continue
        W,H = Image.open(os.path.join(p,f)).size
        rows.append(dict(image_id=f"znsm_{d}_{os.path.splitext(f)[0]}", source="znsm", split="external", device="Microscope-"+mic.group(1),
                         background="", category=cat, n_bacilli=(0 if cat=="Without_bacilli" else ""), label_type="image_level",
                         width=W, height=H, path=f"../dataset/ZNSMiDB (2)/{d}/{f}"))
with open(os.path.join(dst,"master_table.csv"),"w",newline="") as g:
    w = csv.DictWriter(g, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("mendeley jpg:", sum(r["source"]=="mendeley" for r in rows), "| png set aside:", png_moved, "| label files fixed:", fixed)
print("znsm:", sum(r["source"]=="znsm" for r in rows))
print("znsm sizes:", collections.Counter((r["device"], (r["width"],r["height"])) for r in rows if r["source"]=="znsm").most_common(8))


# %% [cell 8]
import os, csv
from PIL import Image
src = "/mnt/user-data/folders/paper4/dataset"
meta = {}
with open(os.path.join(src,"metadata.csv")) as f:
    for r in csv.DictReader(f): meta[os.path.splitext(r["Image_ID"])[0]] = r
print("metadata extensions:", {os.path.splitext(r["Image_ID"])[1] for r in meta.values()})
only_png = []
for split in ["train","val","test"]:
    fs = os.listdir(os.path.join(src,"images",split))
    jpg = {os.path.splitext(f)[0] for f in fs if f.endswith(".jpg")}
    png = {os.path.splitext(f)[0] for f in fs if f.endswith(".png")}
    for s in sorted(png - jpg):
        n = len([l for l in open(os.path.join(src,"labels",split,s+".txt")).read().splitlines() if l.strip()])
        only_png.append((split, s, Image.open(os.path.join(src,"images",split,s+".png")).size, n, meta[s]["Image_ID"], meta[s]["Camera_System"]))
for r in only_png: print(r)


# %% [cell 9]
import os, csv, shutil
from PIL import Image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
src = "/mnt/user-data/folders/paper4/dataset"; dst = "/mnt/user-data/folders/paper4/data_clean"
meta = {}
with open(os.path.join(src,"metadata.csv")) as f:
    for r in csv.DictReader(f): meta[os.path.splitext(r["Image_ID"])[0]] = r
rows = list(csv.DictReader(open(os.path.join(dst,"master_table.csv"))))
have = {r["image_id"] for r in rows if r["source"]=="mendeley"}
added = []
for stem, m in meta.items():
    if stem in have: continue
    split = m["Data_Split"].lower(); f = m["Image_ID"]
    shutil.copy2(os.path.join(src,"images",split,f), os.path.join(dst,"mendeley","images",split,f))
    pngside = os.path.join(dst,"mendeley_png_unlabelled",split,f)
    if os.path.exists(pngside): os.replace(pngside, pngside + ".moved_to_mendeley")  # no delete permission; rename marks it
    lines = [["0"]+l.split()[1:] for l in open(os.path.join(src,"labels",split,stem+".txt")).read().splitlines() if l.strip()]
    with open(os.path.join(dst,"mendeley","labels",split,stem+".txt"),"w") as g: g.write("\n".join(" ".join(l) for l in lines)+"\n")
    W,H = Image.open(os.path.join(src,"images",split,f)).size
    rows.append(dict(image_id=stem, source="mendeley", split=split, device=m["Camera_System"], background=m["Background_Color"], category="",
                     n_bacilli=len(lines), label_type="boxes", width=W, height=H, path=f"mendeley/images/{split}/{f}"))
    added.append((split, stem, f))
with open(os.path.join(dst,"master_table.csv"),"w",newline="") as g:
    w = csv.DictWriter(g, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("added:", len(added), "| mendeley rows now:", sum(r["source"]=="mendeley" for r in rows), "| total rows:", len(rows))
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
for ax, (split, stem, f) in zip(axes, added[:3]):
    im = Image.open(os.path.join(dst,"mendeley","images",split,f)).convert("RGB"); W,H = im.size; ax.imshow(im)
    for l in open(os.path.join(dst,"mendeley","labels",split,stem+".txt")).read().split("\n"):
        if l.strip():
            _,cx,cy,w,h = map(float,l.split()); ax.add_patch(plt.Rectangle(((cx-w/2)*W,(cy-h/2)*H),w*W,h*H,fill=False,ec="lime",lw=1.2))
    ax.set_title(f, fontsize=9); ax.axis("off")
fig.tight_layout(); fig.savefig("/mnt/user-data/folders/paper4/check_png_only_overlay.png", dpi=110); plt.close(fig)


# %% [cell 10]
import os, csv, itertools, collections
import numpy as np
from PIL import Image
dst = "/mnt/user-data/folders/paper4/data_clean"
rows = [r for r in csv.DictReader(open(os.path.join(dst,"master_table.csv"))) if r["source"]=="mendeley"]
def dhash(path, n=16):
    im = Image.open(path).convert("L").resize((n+1, n), Image.LANCZOS)
    a = np.asarray(im, dtype=np.int16); return (a[:,1:] > a[:,:-1]).flatten()
H = np.array([dhash(os.path.join(dst, r["path"])) for r in rows])          # 1438 x 256 bits
orph = []
for split in ["train","val","test"]:
    d = os.path.join(dst,"mendeley_png_unlabelled",split)
    for f in os.listdir(d):
        if f.endswith(".png"): orph.append((split, f, dhash(os.path.join(d,f))))
D = (H[:,None,:] != H[None,:,:]).sum(-1)                                   # Hamming distance /256
iu = np.triu_indices(len(rows), 1)
d = D[iu]
print("pairwise Hamming (of 256): min", d.min(), "| 1st pct", np.percentile(d,1), "| median", np.median(d))
for thr in [10, 20, 30, 40]:
    sel = d <= thr
    pairs = [(rows[i]["split"], rows[j]["split"]) for i,j in zip(iu[0][sel], iu[1][sel])]
    cross = sum(a!=b for a,b in pairs)
    print(f"thr<={thr}: pairs {len(pairs)}, cross-split {cross}", collections.Counter(tuple(sorted(p)) for p in pairs if p[0]!=p[1]))
close = sorted(zip(d, iu[0], iu[1]))[:8]
for dist,i,j in close: print(dist, rows[i]["image_id"], rows[i]["device"], "|", rows[j]["image_id"], rows[j]["device"])
if orph:
    O = np.array([o[2] for o in orph]); DO = (O[:,None,:] != H[None,:,:]).sum(-1).min(1)
    print("orphan png -> nearest labelled image distance: min", DO.min(), "median", np.median(DO))
np.save("/mnt/user-data/folders/paper4/data_clean/.dhash_dist.npy", D)


# %% [cell 11]
import os, csv, collections
import numpy as np
from PIL import Image
dst = "/mnt/user-data/folders/paper4/data_clean"
rows = [r for r in csv.DictReader(open(os.path.join(dst,"master_table.csv"))) if r["source"]=="mendeley"]
D = np.load(os.path.join(dst,".dhash_dist.npy"))
n = len(rows); parent = list(range(n))
def find(x):
    while parent[x]!=x: parent[x]=parent[parent[x]]; x=parent[x]
    return x
I,J = np.where(np.triu(D<=40,1))
for i,j in zip(I,J): parent[find(i)] = find(j)
groups = collections.defaultdict(list)
for i in range(n): groups[find(i)].append(i)
multi = [g for g in groups.values() if len(g)>1]
print("dup groups:", len(multi), "| images in them:", sum(len(g) for g in multi), "| sizes:", collections.Counter(len(g) for g in multi))
print("groups spanning >1 split:", sum(len({rows[i]['split'] for i in g})>1 for g in multi))
print("groups with conflicting camera label:", sum(len({rows[i]['device'] for i in g})>1 for g in multi))
print("groups with conflicting background label:", sum(len({rows[i]['background'] for i in g})>1 for g in multi))
print("groups with differing box count:", sum(len({rows[i]['n_bacilli'] for i in g})>1 for g in multi))
# exact pixel identity within pairs (same size only)
same = diff = 0
for g in multi:
    a = np.asarray(Image.open(os.path.join(dst, rows[g[0]]["path"])).convert("RGB"), dtype=np.int16)
    for k in g[1:]:
        b = np.asarray(Image.open(os.path.join(dst, rows[k]["path"])).convert("RGB"), dtype=np.int16)
        if a.shape==b.shape and np.abs(a-b).mean() < 2: same += 1
        else: diff += 1
print("pairs pixel-identical (MAD<2):", same, "| not identical (resized/recompressed):", diff)
# save group id into table
gid = {i: (f"g{find(i)}" if len(groups[find(i)])>1 else f"u{i}") for i in range(n)}
allrows = list(csv.DictReader(open(os.path.join(dst,"master_table.csv"))))
idx = {r["image_id"]: k for k,r in enumerate(rows)}
for r in allrows: r["dup_group"] = gid[idx[r["image_id"]]] if r["source"]=="mendeley" else ""
with open(os.path.join(dst,"master_table.csv"),"w",newline="") as g:
    w = csv.DictWriter(g, fieldnames=list(allrows[0])); w.writeheader(); w.writerows(allrows)


# %% [cell 12]
import os, csv, collections
import numpy as np
from PIL import Image, ImageFilter
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
dst = "/mnt/user-data/folders/paper4/data_clean"
rows = list(csv.DictReader(open(os.path.join(dst,"master_table.csv"))))
def feats(path):
    im = Image.open(path); im.draft("RGB", (800, 600)); im = im.convert("RGB").resize((640, 480), Image.BILINEAR)
    hsv = np.asarray(im.convert("HSV"))
    h = np.concatenate([np.histogram(hsv[...,c], bins=16, range=(0,256), density=True)[0] for c in range(3)])
    g = np.asarray(im.convert("L"), dtype=np.float32)
    resid = g - np.asarray(im.convert("L").filter(ImageFilter.GaussianBlur(1.5)), dtype=np.float32)
    rgb = np.asarray(im, dtype=np.float32)
    extra = [resid.std(), np.abs(resid).mean(), *rgb.reshape(-1,3).mean(0), *rgb.reshape(-1,3).std(0)]
    return np.concatenate([h, extra])
# Mendeley: one image per dup group, drop groups whose camera labels conflict
groups = collections.defaultdict(list)
for r in rows:
    if r["source"]=="mendeley": groups[r["dup_group"]].append(r)
men = [g[0] for g in groups.values() if len({x["device"] for x in g})==1]
print("Mendeley images after dedup & dropping conflicting groups:", len(men), collections.Counter(r["device"] for r in men))
Xm = np.array([feats(os.path.join(dst, r["path"])) for r in men]); ym = np.array([r["device"] for r in men])
big = np.array([(r["width"],r["height"])==("1632","1224") for r in men])
zn = [r for r in rows if r["source"]=="znsm"]
Xz = np.array([feats(os.path.normpath(os.path.join(dst, r["path"]))) for r in zn]); yz = np.array([r["device"] for r in zn])
np.savez("/mnt/user-data/folders/paper4/data_clean/.camera_feats.npz", Xm=Xm, ym=ym, big=big, Xz=Xz, yz=yz)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
models = {"logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
          "rf": RandomForestClassifier(400, random_state=0, n_jobs=-1)}
rng = np.random.default_rng(0)
def report(name, X, y):
    for mn, m in models.items():
        s = cross_val_score(m, X, y, cv=cv, scoring="balanced_accuracy")
        p = cross_val_score(m, X, rng.permutation(y), cv=cv, scoring="balanced_accuracy")
        print(f"{name:34s} {mn:6s} bal.acc {s.mean():.3f} ± {s.std():.3f} | shuffled-label {p.mean():.3f}")
report("Mendeley camera (all sizes)", Xm, ym)
report("Mendeley camera (1632x1224 only)", Xm[big], ym[big])
report("ZNSM-iDB microscope (3 classes)", Xz, yz)


# %% [cell 13]
import os, csv, shutil, collections, random
root = "/mnt/user-data/folders/paper4"
dst = f"{root}/data_clean"
rows = list(csv.DictReader(open(f"{dst}/master_table.csv")))
men = [r for r in rows if r["source"]=="mendeley"]
groups = collections.defaultdict(list)
for r in men: groups[r["dup_group"]].append(r)
# keep one image per duplicate group: the copy with the most boxes (my pick: fewest missed annotations), ties -> lowest id
keep = [sorted(g, key=lambda r: (-int(r["n_bacilli"]), r["image_id"]))[0] for g in groups.values()]
random.Random(42).shuffle(keep)
n = len(keep); ntr, nva = int(0.8*n), int(0.1*n)
for i, r in enumerate(keep): r["new_split"] = "train" if i < ntr else ("val" if i < ntr+nva else "test")
out = f"{dst}/yolo_mendeley"
for s in ["train","val","test"]:
    os.makedirs(f"{out}/images/{s}", exist_ok=True); os.makedirs(f"{out}/labels/{s}", exist_ok=True)
for r in keep:
    s = r["new_split"]; f = os.path.basename(r["path"]); stem = os.path.splitext(f)[0]
    shutil.copy2(f"{dst}/{r['path']}", f"{out}/images/{s}/{f}")
    shutil.copy2(f"{dst}/mendeley/labels/{r['split']}/{stem}.txt", f"{out}/labels/{s}/{stem}.txt")
with open(f"{out}/split_dedup.csv","w",newline="") as g:
    w = csv.writer(g); w.writerow(["image_id","dup_group","orig_split","new_split","n_bacilli","width","height"])
    for r in sorted(keep, key=lambda r: r["image_id"]): w.writerow([r["image_id"], r["dup_group"], r["split"], r["new_split"], r["n_bacilli"], r["width"], r["height"]])
open(f"{out}/data.yaml","w").write("path: D:/ammar/paper4/data_clean/yolo_mendeley\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: bacillus\n")
c = collections.Counter(r["new_split"] for r in keep)
z = collections.Counter(r["new_split"] for r in keep if r["n_bacilli"]=="0")
print("images kept:", n, "of", len(men), "| per split:", dict(c), "| zero-box per split:", dict(z))
print("boxes per split:", {s: sum(int(r["n_bacilli"]) for r in keep if r["new_split"]==s) for s in c})


# %% [cell 14]
import os, csv, shutil, collections, random
root = "/mnt/user-data/folders/paper4"
dst = f"{root}/data_clean"
rows = list(csv.DictReader(open(f"{dst}/master_table.csv")))
men = [r for r in rows if r["source"]=="mendeley"]
groups = collections.defaultdict(list)
for r in men: groups[r["dup_group"]].append(r)
keep = [sorted(g, key=lambda r: (-int(r["n_bacilli"]), r["image_id"]))[0] for g in groups.values()]
keep.sort(key=lambda r: r["image_id"]); random.Random(42).shuffle(keep)
n = len(keep); ntr, nva = int(0.8*n), int(0.1*n)
for i, r in enumerate(keep): r["new_split"] = "train" if i < ntr else ("val" if i < ntr+nva else "test")
out = f"{dst}/yolo_mendeley"
for s in ["train","val","test"]:
    os.makedirs(f"{out}/images/{s}", exist_ok=True); os.makedirs(f"{out}/labels/{s}", exist_ok=True)
for r in keep:
    s = r["new_split"]; f = os.path.basename(r["path"]); stem = os.path.splitext(f)[0]
    for sub, srcp, ext in [("images", f"{dst}/{r['path']}", os.path.splitext(f)[1]), ("labels", f"{dst}/mendeley/labels/{r['split']}/{stem}.txt", ".txt")]:
        t = f"{out}/{sub}/{s}/{stem}{ext}"
        if not os.path.exists(t): shutil.copy2(srcp, t)
with open(f"{out}/split_dedup.csv","w",newline="") as g:
    w = csv.writer(g); w.writerow(["image_id","dup_group","orig_split","new_split","n_bacilli","width","height"])
    for r in sorted(keep, key=lambda r: r["image_id"]): w.writerow([r["image_id"], r["dup_group"], r["split"], r["new_split"], r["n_bacilli"], r["width"], r["height"]])
open(f"{out}/data.yaml","w").write("path: D:/ammar/paper4/data_clean/yolo_mendeley\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: bacillus\n")
# sanity: every split folder has exactly its images, no stray files from the stopped run
for s in ["train","val","test"]:
    want = {os.path.splitext(os.path.basename(r["path"]))[0] for r in keep if r["new_split"]==s}
    have = {os.path.splitext(f)[0] for f in os.listdir(f"{out}/images/{s}")}
    print(s, "expected", len(want), "present", len(have), "stray", len(have-want), "missing", len(want-have))
c = collections.Counter(r["new_split"] for r in keep)
print("kept:", n, "of", len(men), dict(c), "| zero-box:", dict(collections.Counter(r["new_split"] for r in keep if r["n_bacilli"]=="0")))
print("boxes:", {s: sum(int(r["n_bacilli"]) for r in keep if r["new_split"]==s) for s in c})


# %% [cell 15]
script = r'''"""
paper4 - Step 1: baseline AFB detector (YOLO11n) + raw scores for the conformal step.
Run from VS Code on your own GPU:   python train_baseline.py
Requires:  pip install ultralytics pandas
Outputs go to D:/ammar/paper4/runs/ (weights, metrics, per-image score CSVs).
"""
import os, csv, glob, json
from pathlib import Path

ROOT = Path(r"D:/ammar/paper4")
DATA = ROOT / "data_clean" / "yolo_mendeley" / "data.yaml"
ZNSM = ROOT / "dataset" / "ZNSMiDB (2)"
RUNS = ROOT / "runs"
IMGSZ = 1024          # bacilli are small; do not train at 640
EPOCHS = 100
BATCH = 8             # lower to 4 if CUDA runs out of memory
SEED = 0

def main():
    import torch
    from ultralytics import YOLO
    dev = 0 if torch.cuda.is_available() else "cpu"
    print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")

    # 1) train on the deduplicated Mendeley split
    model = YOLO("yolo11n.pt")
    model.train(data=str(DATA), imgsz=IMGSZ, epochs=EPOCHS, batch=BATCH, seed=SEED, device=dev,
                project=str(RUNS), name="baseline_yolo11n", exist_ok=True, patience=30, plots=True)
    best = RUNS / "baseline_yolo11n" / "weights" / "best.pt"
    model = YOLO(str(best))

    # 2) in-domain test metrics (box level)
    m = model.val(data=str(DATA), split="test", imgsz=IMGSZ, device=dev, conf=0.001,
                  project=str(RUNS), name="baseline_test", exist_ok=True)
    summary = {"test_mAP50": float(m.box.map50), "test_mAP50_95": float(m.box.map),
               "test_precision": float(m.box.mp), "test_recall": float(m.box.mr)}
    print(summary)

    # 3) raw detections (low threshold) on Mendeley val/test -> calibration & evaluation for conformal risk control
    out_rows = []
    for split in ["val", "test"]:
        img_dir = DATA.parent / "images" / split
        for r in model.predict(source=str(img_dir), imgsz=IMGSZ, conf=0.001, device=dev, stream=True, verbose=False):
            stem = Path(r.path).stem
            b = r.boxes
            for xywhn, c in zip(b.xywhn.tolist(), b.conf.tolist()):
                out_rows.append(["mendeley", split, stem, *xywhn, c])
    with open(RUNS / "scores_mendeley_boxes.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["source","split","image_id","cx","cy","w","h","conf"]); w.writerows(out_rows)

    # 4) external shift: ZNSM-iDB, image level (no boxes there) -> max score + top-k scores per image
    zrows = []
    for d in sorted(p for p in ZNSM.iterdir() if p.is_dir()):
        cat = d.name.split("_Microscope")[0].replace("_Seg", "")
        mic = "Microscope-" + d.name.split("Microscope-")[1][0]
        files = [p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".bmp")]
        for f, r in zip(files, model.predict(source=[str(p) for p in files], imgsz=IMGSZ, conf=0.001, device=dev, stream=True, verbose=False)):
            cs = sorted(r.boxes.conf.tolist(), reverse=True)
            zrows.append([f.name, d.name, cat, mic, int(cat != "Without_bacilli"), len(cs),
                          cs[0] if cs else 0.0, json.dumps([round(x, 4) for x in cs[:50]])])
    with open(RUNS / "scores_znsm_images.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["file","folder","category","microscope","positive","n_det","max_conf","top50_conf"]); w.writerows(zrows)

    json.dump(summary, open(RUNS / "baseline_summary.json", "w"), indent=2)
    print("done ->", RUNS)

if __name__ == "__main__":
    main()
'''
open("/mnt/user-data/folders/paper4/train_baseline.py", "w", encoding="utf-8").write(script)
readme = """paper4 - how to run step 1 (VS Code, your GPU)
1. Open folder D:\\ammar\\paper4 in VS Code, select your Python interpreter (conda env with a CUDA build of PyTorch).
2. In the terminal:  pip install ultralytics pandas
3. Check the GPU:     python -c "import torch; print(torch.cuda.is_available())"   -> must print True
4. Run:              python train_baseline.py
Outputs: runs/baseline_yolo11n (weights, curves), runs/baseline_summary.json,
         runs/scores_mendeley_boxes.csv, runs/scores_znsm_images.csv
When it finishes, tell Claude: the conformal step reads those two CSV files.
"""
open("/mnt/user-data/folders/paper4/README_step1.txt", "w", encoding="utf-8").write(readme)
print("written")


# %% [cell 16]
import os, csv
out = "/mnt/user-data/folders/paper4/data_clean/yolo_mendeley"
keep = {r["image_id"]: r["new_split"] for r in csv.DictReader(open(f"{out}/split_dedup.csv"))}
trash = "/mnt/user-data/folders/paper4/data_clean/_to_delete_stray_from_stopped_run"
moved = 0
for sub in ["images", "labels"]:
    for s in ["train","val","test"]:
        d = f"{out}/{sub}/{s}"
        for f in os.listdir(d):
            stem = os.path.splitext(f)[0]
            if keep.get(stem) != s:
                os.makedirs(f"{trash}/{sub}/{s}", exist_ok=True); os.replace(f"{d}/{f}", f"{trash}/{sub}/{s}/{f}"); moved += 1
print("moved:", moved)
for s in ["train","val","test"]:
    imgs = {os.path.splitext(f)[0] for f in os.listdir(f"{out}/images/{s}")}
    labs = {os.path.splitext(f)[0] for f in os.listdir(f"{out}/labels/{s}")}
    print(s, "images", len(imgs), "labels", len(labs), "match", imgs==labs, "all assigned here", all(keep[x]==s for x in imgs))
sets = {s: {os.path.splitext(f)[0] for f in os.listdir(f"{out}/images/{s}")} for s in ["train","val","test"]}
print("overlap train/val:", len(sets["train"]&sets["val"]), "train/test:", len(sets["train"]&sets["test"]), "val/test:", len(sets["val"]&sets["test"]))


# %% [cell 17]
import os, csv, json, collections
import numpy as np
from sklearn.metrics import roc_auc_score
R = "/mnt/user-data/folders/paper4/runs"
print(json.load(open(f"{R}/baseline_summary.json")))
z = list(csv.DictReader(open(f"{R}/scores_znsm_images.csv")))
y = np.array([int(r["positive"]) for r in z]); s = np.array([float(r["max_conf"]) for r in z])
mic = np.array([r["microscope"] for r in z]); cat = np.array([r["category"] for r in z])
print("ZNSM images:", len(z), "| AUROC all: %.3f" % roc_auc_score(y, s))
for m in sorted(set(mic)):
    k = mic==m; print(m, "AUROC %.3f" % roc_auc_score(y[k], s[k]), "| n_pos", y[k].sum(), "n_neg", (1-y[k]).sum())
print("\nmedian max_conf by category x microscope:")
for c in sorted(set(cat)):
    print(f"  {c:26s}", {m: round(float(np.median(s[(cat==c)&(mic==m)])),3) for m in sorted(set(mic)) if ((cat==c)&(mic==m)).any()})
# image sizes per microscope x category (resolution confound?)
from PIL import Image
base = "/mnt/user-data/folders/paper4/dataset/ZNSMiDB (2)"
sz = collections.Counter()
for r in z:
    if r["microscope"]=="Microscope-3":
        sz[(r["category"], Image.open(os.path.join(base, r["folder"], r["file"])).size)] += 1
print("\nMicroscope-3 sizes by category:"); [print("  ", k, v) for k,v in sorted(sz.items())]


# %% [cell 18]
import os, csv
import numpy as np
from PIL import Image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = "/mnt/user-data/folders/paper4/runs"; base = "/mnt/user-data/folders/paper4/dataset/ZNSMiDB (2)"
z = list(csv.DictReader(open(f"{R}/scores_znsm_images.csv")))
def pick(mic, cat, hi=True, k=3):
    rr = sorted([r for r in z if r["microscope"]==mic and r["category"]==cat], key=lambda r: float(r["max_conf"]), reverse=hi)
    return rr[:k]
panels = [("M3 negative, highest score", pick("Microscope-3","Without_bacilli",True)),
          ("M3 Autofocus positive, lowest score", pick("Microscope-3","Autofocus",False)),
          ("M1 negative, for comparison", pick("Microscope-1","Without_bacilli",True))]
fig, axes = plt.subplots(3, 3, figsize=(15, 10))
for row, (title, rr) in enumerate(panels):
    for col, r in enumerate(rr):
        im = Image.open(os.path.join(base, r["folder"], r["file"])); im.draft("RGB",(900,700)); im = im.convert("RGB")
        ax = axes[row, col]; ax.imshow(im); ax.axis("off")
        ax.set_title(f"{title}\n{r['file']}  max_conf={float(r['max_conf']):.2f}  n_det={r['n_det']}", fontsize=8)
fig.tight_layout(); fig.savefig("/mnt/user-data/folders/paper4/check_m3.png", dpi=100); plt.close(fig)


# %% [cell 19]
import os, csv, collections
import numpy as np
R = "/mnt/user-data/folders/paper4/runs"; Y = "/mnt/user-data/folders/paper4/data_clean/yolo_mendeley"
det = collections.defaultdict(list)
for r in csv.DictReader(open(f"{R}/scores_mendeley_boxes.csv")):
    det[(r["split"], r["image_id"])].append([float(r[k]) for k in ["cx","cy","w","h","conf"]])
def iou(a, B):
    ax1,ay1,ax2,ay2 = a[0]-a[2]/2, a[1]-a[3]/2, a[0]+a[2]/2, a[1]+a[3]/2
    bx1,by1,bx2,by2 = B[:,0]-B[:,2]/2, B[:,1]-B[:,3]/2, B[:,0]+B[:,2]/2, B[:,1]+B[:,3]/2
    iw = np.clip(np.minimum(ax2,bx2)-np.maximum(ax1,bx1),0,None); ih = np.clip(np.minimum(ay2,by2)-np.maximum(ay1,by1),0,None)
    inter = iw*ih; return inter/(a[2]*a[3]+B[:,2]*B[:,3]-inter+1e-12)
# per image: for each GT box, the highest conf of any detection overlapping it with IoU>=0.5 (greedy-free "is it covered at threshold t")
imgs = []
for s in ["val","test"]:
    for f in sorted(os.listdir(f"{Y}/labels/{s}")):
        stem = f[:-4]
        gt = np.array([list(map(float,l.split()[1:])) for l in open(f"{Y}/labels/{s}/{f}").read().splitlines() if l.strip()]).reshape(-1,4)
        D = np.array(det.get((s,stem), [])).reshape(-1,5)
        cover = np.array([D[iou(g, D[:,:4])>=0.5, 4].max() if len(D) and (iou(g, D[:,:4])>=0.5).any() else 0.0 for g in gt])
        imgs.append(dict(split=s, id=stem, cover=cover, det_conf=D[:,4]))
pos = [im for im in imgs if len(im["cover"])>0]
print("images val+test:", len(imgs), "| with >=1 bacillus:", len(pos), "| GT boxes:", sum(len(im["cover"]) for im in pos))
lams = np.linspace(0, 0.6, 601)
FNR = np.array([[np.mean(im["cover"] < l) for l in lams] for im in pos])      # n_img x n_lambda, monotone in lambda
NDET = np.array([[np.sum(im["det_conf"] >= l) for l in lams] for im in pos])
np.savez(f"{R}/crc_mendeley_curves.npz", lams=lams, FNR=FNR, NDET=NDET, ids=[im["id"] for im in pos], split=[im["split"] for im in pos])
rng = np.random.default_rng(0); n = len(pos); ncal = n//2
print("\nConformal risk control, 2000 random calib/test splits of val+test (half/half), loss = per-image miss rate, IoU>=0.5")
for alpha in [0.10, 0.20, 0.30]:
    realized, lamhat, ndet = [], [], []
    for _ in range(2000):
        p = rng.permutation(n); c, t = p[:ncal], p[ncal:]
        Rc = FNR[c].mean(0); ok = (ncal/(ncal+1))*Rc + 1/(ncal+1) <= alpha   # CRC bound, loss in [0,1]
        j = np.where(ok)[0].max() if ok.any() else 0                          # largest lambda meeting bound
        lamhat.append(lams[j]); realized.append(FNR[t, j].mean()); ndet.append(NDET[t, j].mean())
    realized = np.array(realized)
    print(f"alpha={alpha:.2f}: lambda median {np.median(lamhat):.3f} | test miss rate mean {realized.mean():.3f} "
          f"(P[>alpha]={np.mean(realized>alpha):.3f}) | detections/img {np.mean(ndet):.1f} vs true bacilli/img {np.mean([len(im['cover']) for im in pos]):.1f}")
print("\nreference: miss rate at conf 0.25 =", round(FNR[:, np.searchsorted(lams, 0.25)].mean(), 3))


# %% [cell 20]
import os, csv
import numpy as np
from PIL import Image, ImageFilter
R = "/mnt/user-data/folders/paper4/runs"; base = "/mnt/user-data/folders/paper4/dataset/ZNSMiDB (2)"
z = list(csv.DictReader(open(f"{R}/scores_znsm_images.csv")))
H, SH = [], []
for r in z:
    im = Image.open(os.path.join(base, r["folder"], r["file"])); im.draft("RGB", (1000, 750)); g = im.convert("L")
    a = np.asarray(g.resize((17, 16), Image.LANCZOS), dtype=np.int16); H.append((a[:,1:] > a[:,:-1]).flatten())
    g2 = np.asarray(g.resize((800, 600), Image.BILINEAR), dtype=np.float32)
    lap = np.asarray(Image.fromarray(g2.astype(np.uint8)).filter(ImageFilter.FIND_EDGES), dtype=np.float32)
    SH.append(lap.var())
H = np.array(H); SH = np.array(SH)
mic = np.array([r["microscope"] for r in z]); n = len(z)
parent = list(range(n))
def find(x):
    while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
    return x
for m in set(mic):
    idx = np.where(mic == m)[0]
    D = (H[idx][:, None, :] != H[idx][None, :, :]).sum(-1)
    I, J = np.where(np.triu(D <= 40, 1))
    for i, j in zip(idx[I], idx[J]): parent[find(i)] = find(j)
grp = np.array([find(i) for i in range(n)])
np.savez(f"{R}/znsm_hash_sharp.npz", grp=grp, sharp=SH, files=np.array([r["folder"]+"/"+r["file"] for r in z]))
cat = np.array([r["category"] for r in z])
for m in sorted(set(mic)):
    for c in ["Without_bacilli", "Autofocus", "Single_or_few", "Overlapping"]:
        k = (mic==m)&(cat==c)
        if k.any(): print(m, c, "images", k.sum(), "-> independent fields", len(set(grp[k])), "| median sharpness %.1f" % np.median(SH[k]))


# %% [cell 21]
import csv, collections
import numpy as np
from sklearn.metrics import roc_auc_score
R = "/mnt/user-data/folders/paper4/runs"
# source: Mendeley image-level max score (val+test images with >=1 bacillus)
cur = np.load(f"{R}/crc_mendeley_curves.npz", allow_pickle=True)
mx = collections.defaultdict(float)
for r in csv.DictReader(open(f"{R}/scores_mendeley_boxes.csv")):
    k = r["image_id"]; mx[k] = max(mx[k], float(r["conf"]))
src = np.array([mx[i] for i in cur["ids"]])
z = list(csv.DictReader(open(f"{R}/scores_znsm_images.csv"))); hs = np.load(f"{R}/znsm_hash_sharp.npz", allow_pickle=True)
s = np.array([float(r["max_conf"]) for r in z]); cat = np.array([r["category"] for r in z]); mic = np.array([r["microscope"] for r in z])
grp = hs["grp"]; sharp = hs["sharp"]; ndet = np.array([int(r["n_det"]) for r in z])
pos = (cat != "Without_bacilli") & (cat != "Autofocus"); neg = cat == "Without_bacilli"; unread = cat == "Autofocus"
def tau(cal, a):  # conformal lower threshold: P(score < tau) <= a for an exchangeable new positive
    k = int(np.floor(a * (len(cal) + 1))); return 0.0 if k == 0 else np.sort(cal)[k - 1]
rows = []
print("A) threshold calibrated on Mendeley (n=%d positive images), applied unchanged" % len(src))
for a in [0.05, 0.10]:
    t = tau(src, a)
    for m in sorted(set(mic)):
        P = pos & (mic == m); N = neg & (mic == m)
        miss = np.mean(s[P] < t); fa = np.mean(s[N] >= t)
        print(f"  alpha={a:.2f} tau={t:.3f} {m}: miss rate {miss:.3f} (target <= {a}) | false alarm on negatives {fa:.2f} (neg fields {len(set(grp[N]))})")
        rows.append(["source_only", a, m, 0, round(t,4), round(miss,4), round(fa,4)])
print("\nB) recalibrate on m positive images from the target microscope (distinct fields), test on positives from other fields; 1000 draws")
rng = np.random.default_rng(0)
for a in [0.05, 0.10]:
    for m in sorted(set(mic)):
        P = np.where(pos & (mic == m))[0]; gP = grp[P]; ug = np.unique(gP)
        for mcal in [10, 20, 50]:
            real, taus = [], []
            for _ in range(1000):
                cg = rng.choice(ug, size=mcal, replace=False)
                cal = np.array([s[P][gP == g][rng.integers((gP == g).sum())] for g in cg])
                t = tau(cal, a); test = ~np.isin(gP, cg)
                real.append(np.mean(s[P][test] < t)); taus.append(t)
            real = np.array(real)
            print(f"  alpha={a:.2f} {m} m={mcal:2d}: miss mean {real.mean():.3f} | P[miss>alpha] {np.mean(real>a):.2f} | tau median {np.median(taus):.3f}")
            rows.append([f"target_m{mcal}", a, m, mcal, round(float(np.median(taus)),4), round(float(real.mean()),4), ""])
with open(f"{R}/transfer_results.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["setting","alpha","microscope","n_cal","tau","miss_rate","false_alarm"]); w.writerows(rows)
print("\nC) unreadable gate: can a score flag Autofocus frames vs readable images (per microscope AUROC)")
for m in sorted(set(mic)):
    k = (mic == m) & (unread | pos | neg); yk = unread[k].astype(int)
    print(f"  {m}: low sharpness {roc_auc_score(yk, -sharp[k]):.3f} | low max score {roc_auc_score(yk, -s[k]):.3f} | few detections {roc_auc_score(yk, -ndet[k]):.3f}")


# %% [cell 22]
print("False alarm on target negatives at the recalibrated threshold (1000 draws, m positives from distinct fields)")
for a in [0.05, 0.10]:
    for m in ["Microscope-1", "Microscope-2"]:
        P = np.where(pos & (mic == m))[0]; gP = grp[P]; ug = np.unique(gP); N = neg & (mic == m)
        for mcal in [20, 50]:
            fa, miss = [], []
            for _ in range(1000):
                cg = rng.choice(ug, size=mcal, replace=False)
                cal = np.array([s[P][gP == g][rng.integers((gP == g).sum())] for g in cg]); t = tau(cal, a)
                fa.append(np.mean(s[N] >= t)); miss.append(np.mean(s[P][~np.isin(gP, cg)] < t))
            print(f"  alpha={a:.2f} {m} m={mcal}: sensitivity {1-np.mean(miss):.3f} | specificity {1-np.mean(fa):.3f}")
print("\nScore distribution, negatives vs positives (quantiles 10/50/90%):")
for m in ["Microscope-1", "Microscope-2", "Microscope-3"]:
    print(f"  {m}: neg {np.round(np.quantile(s[neg&(mic==m)],[.1,.5,.9]),3)} | pos {np.round(np.quantile(s[pos&(mic==m)],[.1,.5,.9]),3)}")


# %% [cell 23]
import json
top = [np.array(json.loads(r["top50_conf"])) for r in z]
def topk_mean(k): return np.array([t[:k].mean() if len(t) else 0.0 for t in top])
def count_above(th): return np.array([(t >= th).sum() for t in top])
cands = {"max (current)": s, "mean top-3": topk_mean(3), "mean top-5": topk_mean(5), "mean top-10": topk_mean(10),
         "count >=0.10": count_above(0.10), "count >=0.25": count_above(0.25)}
print("AUROC positive vs negative (readable images only, Autofocus excluded)")
for name, v in cands.items():
    out = []
    for m in ["Microscope-1", "Microscope-2", "Microscope-3"]:
        k = (pos | neg) & (mic == m); out.append(f"{m[-1]}: {roc_auc_score(pos[k].astype(int), v[k]):.3f}")
    print(f"  {name:14s}", " | ".join(out))
print("\nby positive category (M1+M2), median max score:", {c: round(float(np.median(s[(cat==c)&np.isin(mic,['Microscope-1','Microscope-2'])])),3) for c in sorted(set(cat[pos]))})


# %% [cell 24]
s10 = topk_mean(10)
src10 = []
tops_m = collections.defaultdict(list)
for r in csv.DictReader(open(f"{R}/scores_mendeley_boxes.csv")): tops_m[r["image_id"]].append(float(r["conf"]))
src10 = np.array([np.mean(sorted(tops_m[i], reverse=True)[:10]) for i in cur["ids"]])
print("Score = mean of top-10 detection confidences")
for a in [0.05, 0.10]:
    t = tau(src10, a)
    print(f" A) alpha={a:.2f} source-only tau={t:.3f}:", {m[-1]: f"sens {1-np.mean(s10[pos&(mic==m)]<t):.3f} spec {1-np.mean(s10[neg&(mic==m)]>=t):.3f}" for m in ["Microscope-1","Microscope-2"]})
    for m in ["Microscope-1", "Microscope-2"]:
        P = np.where(pos & (mic == m))[0]; gP = grp[P]; ug = np.unique(gP); N = neg & (mic == m)
        for mcal in [20, 50]:
            fa, miss = [], []
            for _ in range(1000):
                cg = rng.choice(ug, size=mcal, replace=False)
                cal = np.array([s10[P][gP == g][rng.integers((gP == g).sum())] for g in cg]); t = tau(cal, a)
                fa.append(np.mean(s10[N] >= t)); miss.append(np.mean(s10[P][~np.isin(gP, cg)] < t))
            miss = np.array(miss)
            print(f" B) alpha={a:.2f} {m} m={mcal}: sensitivity {1-miss.mean():.3f} (P[miss>alpha] {np.mean(miss>a):.2f}) | specificity {1-np.mean(fa):.3f}")


# %% [cell 25]
def tau_hi(cal_neg, b):  # conformal upper threshold: P(neg score >= tau_hi) <= b
    k = int(np.ceil((1 - b) * (len(cal_neg) + 1)));  return np.inf if k > len(cal_neg) else np.sort(cal_neg)[k - 1] + 1e-9
res = []
print("Three-way selective rule, target-calibrated: score < tau_lo -> NEGATIVE, score >= tau_hi -> POSITIVE, else REFER")
print("score = mean top-10; m positives + m negatives from distinct fields of the target microscope; 1000 draws\n")
for (a, b) in [(0.05, 0.05), (0.05, 0.10), (0.10, 0.10)]:
    for m in ["Microscope-1", "Microscope-2"]:
        P = np.where(pos & (mic == m))[0]; gP = grp[P]; uP = np.unique(gP)
        Nn = np.where(neg & (mic == m))[0]; gN = grp[Nn]; uN = np.unique(gN)
        for mcal in [20]:
            out = collections.defaultdict(list)
            for _ in range(1000):
                cp = rng.choice(uP, mcal, replace=False); cn = rng.choice(uN, mcal, replace=False)
                lo = tau(np.array([s10[P][gP==g][0] for g in cp]), a); hi = tau_hi(np.array([s10[Nn][gN==g][0] for g in cn]), b)
                hi = max(hi, lo)
                tp = s10[P][~np.isin(gP, cp)]; tn = s10[Nn][~np.isin(gN, cn)]
                out["miss"].append(np.mean(tp < lo)); out["fp"].append(np.mean(tn >= hi))
                out["refer_pos"].append(np.mean((tp >= lo) & (tp < hi))); out["refer_neg"].append(np.mean((tn >= lo) & (tn < hi)))
                out["auto_neg_correct"].append(np.mean(tn < lo))
            o = {k: np.mean(v) for k, v in out.items()}
            print(f"alpha={a:.2f} beta={b:.2f} {m}: missed positives {o['miss']:.3f} | false positives {o['fp']:.3f} | "
                  f"referred: positives {o['refer_pos']:.2f}, negatives {o['refer_neg']:.2f} | negatives auto-cleared {o['auto_neg_correct']:.2f}")
            res.append([a, b, m, mcal, *[round(o[k],4) for k in ["miss","fp","refer_pos","refer_neg","auto_neg_correct"]]])
with open(f"{R}/selective_results.csv","w",newline="") as f:
    w = csv.writer(f); w.writerow(["alpha","beta","microscope","n_cal_each","missed_pos","false_pos","referred_pos","referred_neg","neg_auto_cleared"]); w.writerows(res)


# %% [cell 26]
src = open("/mnt/user-data/folders/paper4/train_baseline.py", encoding="utf-8").read()
new = src.replace('"""\npaper4 - Step 1: baseline AFB detector (YOLO11n) + raw scores for the conformal step.',
                  '"""\npaper4 - Step 2: same detector, trained with strong stain-colour and scale augmentation.\nOnly the augmentation differs from train_baseline.py (same data, split, seed, epochs).')
new = new.replace('Run from VS Code on your own GPU:   python train_baseline.py', 'Run from VS Code on your own GPU:   python train_stainaug.py')
new = new.replace('SEED = 0\n', 'SEED = 0\nTAG = "stainaug"\n# Augmentation (Ultralytics defaults in brackets): hue shift and saturation/brightness cover\n# the stain-colour differences between labs; wider scale covers the different magnifications.\nAUG = dict(hsv_h=0.10, hsv_s=0.90, hsv_v=0.50,   # [0.015, 0.7, 0.4]\n           scale=0.70, degrees=10.0, flipud=0.5, # [0.5, 0.0, 0.0]\n           mixup=0.05)                            # [0.0]\n')
new = new.replace('project=str(RUNS), name="baseline_yolo11n", exist_ok=True, patience=30, plots=True)',
                  'project=str(RUNS), name=f"{TAG}_yolo11n", exist_ok=True, patience=30, plots=True, **AUG)')
new = new.replace('best = RUNS / "baseline_yolo11n" / "weights" / "best.pt"', 'best = RUNS / f"{TAG}_yolo11n" / "weights" / "best.pt"')
new = new.replace('name="baseline_test"', 'name=f"{TAG}_test"')
new = new.replace('RUNS / "scores_mendeley_boxes.csv"', 'RUNS / f"scores_mendeley_boxes_{TAG}.csv"')
new = new.replace('RUNS / "scores_znsm_images.csv"', 'RUNS / f"scores_znsm_images_{TAG}.csv"')
new = new.replace('RUNS / "baseline_summary.json"', 'RUNS / f"{TAG}_summary.json"')
assert new.count("TAG") >= 7 and "**AUG" in new, "edit failed"
open("/mnt/user-data/folders/paper4/train_stainaug.py", "w", encoding="utf-8").write(new)
import difflib
for l in difflib.unified_diff(src.splitlines(), new.splitlines(), lineterm="", n=0):
    if l.startswith(("+","-")) and not l.startswith(("+++","---")): print(l)


# %% [cell 27]
import os, csv, json, collections
import numpy as np
from sklearn.metrics import roc_auc_score
R = "/mnt/user-data/folders/paper4/runs"; Y = "/mnt/user-data/folders/paper4/data_clean/yolo_mendeley"
hs = np.load(f"{R}/znsm_hash_sharp.npz", allow_pickle=True); grp = hs["grp"]
print("files present:", [f for f in os.listdir(R) if "stainaug" in f])
def tau(cal, a):
    k = int(np.floor(a*(len(cal)+1))); return 0.0 if k == 0 else np.sort(cal)[k-1]
def tau_hi(cal, b):
    k = int(np.ceil((1-b)*(len(cal)+1))); return np.inf if k > len(cal) else np.sort(cal)[k-1] + 1e-9
def iou(a, B):
    ax1,ay1,ax2,ay2 = a[0]-a[2]/2, a[1]-a[3]/2, a[0]+a[2]/2, a[1]+a[3]/2
    bx1,by1,bx2,by2 = B[:,0]-B[:,2]/2, B[:,1]-B[:,3]/2, B[:,0]+B[:,2]/2, B[:,1]+B[:,3]/2
    iw = np.clip(np.minimum(ax2,bx2)-np.maximum(ax1,bx1),0,None); ih = np.clip(np.minimum(ay2,by2)-np.maximum(ay1,by1),0,None)
    inter = iw*ih; return inter/(a[2]*a[3]+B[:,2]*B[:,3]-inter+1e-12)
def evaluate(tag):
    sfx = "" if tag == "baseline" else f"_{tag}"
    out = {"summary": json.load(open(f"{R}/{tag}_summary.json"))}
    # Mendeley: per-image miss-rate curves + image top-10 score
    det = collections.defaultdict(list)
    for r in csv.DictReader(open(f"{R}/scores_mendeley_boxes{sfx}.csv")):
        det[(r["split"], r["image_id"])].append([float(r[k]) for k in ["cx","cy","w","h","conf"]])
    lams = np.linspace(0, 0.6, 601); FNR, src = [], []
    for s in ["val","test"]:
        for f in sorted(os.listdir(f"{Y}/labels/{s}")):
            gt = np.array([list(map(float,l.split()[1:])) for l in open(f"{Y}/labels/{s}/{f}").read().splitlines() if l.strip()]).reshape(-1,4)
            if not len(gt): continue
            D = np.array(det.get((s,f[:-4]), [])).reshape(-1,5)
            cover = np.array([D[iou(g,D[:,:4])>=0.5,4].max() if len(D) and (iou(g,D[:,:4])>=0.5).any() else 0.0 for g in gt])
            FNR.append([np.mean(cover < l) for l in lams]); src.append(np.mean(sorted(D[:,4], reverse=True)[:10]) if len(D) else 0.0)
    FNR = np.array(FNR); src = np.array(src); rng = np.random.default_rng(0); n = len(FNR); h = n//2
    for a in [0.10, 0.20]:
        real = []
        for _ in range(2000):
            p = rng.permutation(n); c, t = p[:h], p[h:]
            ok = (h/(h+1))*FNR[c].mean(0) + 1/(h+1) <= a; j = np.where(ok)[0].max() if ok.any() else 0
            real.append(FNR[t,j].mean())
        out[f"crc_miss_a{a}"] = float(np.mean(real))
    out["detector_floor_miss"] = float(FNR[:,0].mean())
    # ZNSM
    z = list(csv.DictReader(open(f"{R}/scores_znsm_images{sfx}.csv")))
    s10 = np.array([np.mean(json.loads(r["top50_conf"])[:10]) if json.loads(r["top50_conf"]) else 0.0 for r in z])
    cat = np.array([r["category"] for r in z]); mic = np.array([r["microscope"] for r in z])
    pos = (cat!="Without_bacilli")&(cat!="Autofocus"); neg = cat=="Without_bacilli"
    for m in ["Microscope-1","Microscope-2","Microscope-3"]:
        k = (pos|neg)&(mic==m); out[f"auroc_{m[-1]}"] = roc_auc_score(pos[k].astype(int), s10[k])
    for a in [0.05, 0.10]:
        t = tau(src, a)
        for m in ["Microscope-1","Microscope-2"]: out[f"srconly_miss_a{a}_{m[-1]}"] = float(np.mean(s10[pos&(mic==m)] < t))
    rng = np.random.default_rng(1)
    for (a,b) in [(0.05,0.05),(0.10,0.10)]:
        for m in ["Microscope-1","Microscope-2"]:
            P = np.where(pos&(mic==m))[0]; gP = grp[P]; uP = np.unique(gP); Nn = np.where(neg&(mic==m))[0]; gN = grp[Nn]; uN = np.unique(gN)
            acc = collections.defaultdict(list)
            for _ in range(1000):
                cp = rng.choice(uP, 20, replace=False); cn = rng.choice(uN, 20, replace=False)
                lo = tau(np.array([s10[P][gP==g][0] for g in cp]), a); hi = max(tau_hi(np.array([s10[Nn][gN==g][0] for g in cn]), b), lo)
                tp = s10[P][~np.isin(gP,cp)]; tn = s10[Nn][~np.isin(gN,cn)]
                acc["miss"].append(np.mean(tp<lo)); acc["fp"].append(np.mean(tn>=hi))
                acc["refer_pos"].append(np.mean((tp>=lo)&(tp<hi))); acc["refer_neg"].append(np.mean((tn>=lo)&(tn<hi)))
            for k2,v in acc.items(): out[f"sel_a{a}_{m[-1]}_{k2}"] = float(np.mean(v))
    return out
res = {t: evaluate(t) for t in ["baseline","stainaug"]}
json.dump(res, open(f"{R}/comparison_baseline_vs_stainaug.json","w"), indent=2)
keys = list(res["stainaug"].keys())
print(f"{'metric':32s} {'baseline':>10s} {'stainaug':>10s}")
for k in keys:
    if k == "summary":
        for kk in res["baseline"]["summary"]: print(f"{kk:32s} {res['baseline']['summary'][kk]:10.3f} {res['stainaug']['summary'][kk]:10.3f}")
    else: print(f"{k:32s} {res['baseline'][k]:10.3f} {res['stainaug'][k]:10.3f}")


# %% [cell 28]
import os, csv, json, collections
import numpy as np
R = "/mnt/user-data/folders/paper4/runs"; Y = "/mnt/user-data/folders/paper4/data_clean/yolo_mendeley"
def iou(a, B):
    ax1,ay1,ax2,ay2 = a[0]-a[2]/2, a[1]-a[3]/2, a[0]+a[2]/2, a[1]+a[3]/2
    bx1,by1,bx2,by2 = B[:,0]-B[:,2]/2, B[:,1]-B[:,3]/2, B[:,0]+B[:,2]/2, B[:,1]+B[:,3]/2
    iw = np.clip(np.minimum(ax2,bx2)-np.maximum(ax1,bx1),0,None); ih = np.clip(np.minimum(ay2,by2)-np.maximum(ay1,by1),0,None)
    inter = iw*ih; return inter/(a[2]*a[3]+B[:,2]*B[:,3]-inter+1e-12)
res = json.load(open(f"{R}/comparison_baseline_vs_stainaug.json"))
for tag in ["baseline", "stainaug"]:
    sfx = "" if tag == "baseline" else f"_{tag}"
    det = collections.defaultdict(list)
    for r in csv.DictReader(open(f"{R}/scores_mendeley_boxes{sfx}.csv")):
        det[(r["split"], r["image_id"])].append([float(r[k]) for k in ["cx","cy","w","h","conf"]])
    lams = np.linspace(0, 0.6, 601); FNR = []
    for s in ["val","test"]:
        for f in sorted(os.listdir(f"{Y}/labels/{s}")):
            gt = np.array([list(map(float,l.split()[1:])) for l in open(f"{Y}/labels/{s}/{f}").read().splitlines() if l.strip()]).reshape(-1,4)
            if not len(gt): continue
            D = np.array(det.get((s,f[:-4]), [])).reshape(-1,5)
            # FIX: a bacillus that no detection overlaps gets -1, so it stays missed at every threshold
            cover = np.array([D[iou(g,D[:,:4])>=0.5,4].max() if len(D) and (iou(g,D[:,:4])>=0.5).any() else -1.0 for g in gt])
            FNR.append([np.mean(cover < l) for l in lams])
    FNR = np.array(FNR); rng = np.random.default_rng(0); n = len(FNR); h = n//2
    res[tag]["detector_floor_miss"] = float(FNR[:,0].mean())
    for a in [0.10, 0.20]:
        real, feasible = [], 0
        for _ in range(2000):
            p = rng.permutation(n); c, t = p[:h], p[h:]
            ok = (h/(h+1))*FNR[c].mean(0) + 1/(h+1) <= a
            if ok.any(): feasible += 1; j = np.where(ok)[0].max()
            else: j = 0
            real.append(FNR[t,j].mean())
        res[tag][f"crc_miss_a{a}"] = float(np.mean(real)); res[tag][f"crc_feasible_a{a}"] = feasible/2000
    print(tag, {k: round(v,3) for k,v in res[tag].items() if k.startswith(("crc","detector"))})
json.dump(res, open(f"{R}/comparison_baseline_vs_stainaug.json","w"), indent=2)


# %% [cell 29]
src = open("/mnt/user-data/folders/paper4/train_baseline.py", encoding="utf-8").read()
new = src.replace('"""\npaper4 - Step 1: baseline AFB detector (YOLO11n) + raw scores for the conformal step.',
                  '"""\npaper4 - Step 3: larger detector (YOLO11s) at a higher image size, to lower the detector floor.\nSame data, split, seed, epochs and (default) augmentation as train_baseline.py.')
new = new.replace('Run from VS Code on your own GPU:   python train_baseline.py', 'Run from VS Code on your own GPU:   python train_yolo11s.py')
new = new.replace('IMGSZ = 1024          # bacilli are small; do not train at 640', 'IMGSZ = 1280          # higher than the baseline (1024) to keep small bacilli')
new = new.replace('BATCH = 8             # lower to 4 if CUDA runs out of memory', 'BATCH = 4             # lower to 2 if CUDA runs out of memory')
new = new.replace('SEED = 0\n', 'SEED = 0\nTAG = "y11s1280"\n')
new = new.replace('model = YOLO("yolo11n.pt")', 'model = YOLO("yolo11s.pt")')
new = new.replace('name="baseline_yolo11n"', 'name=f"{TAG}"')
new = new.replace('best = RUNS / "baseline_yolo11n" / "weights" / "best.pt"', 'best = RUNS / TAG / "weights" / "best.pt"')
new = new.replace('name="baseline_test"', 'name=f"{TAG}_test"')
new = new.replace('RUNS / "scores_mendeley_boxes.csv"', 'RUNS / f"scores_mendeley_boxes_{TAG}.csv"')
new = new.replace('RUNS / "scores_znsm_images.csv"', 'RUNS / f"scores_znsm_images_{TAG}.csv"')
new = new.replace('RUNS / "baseline_summary.json"', 'RUNS / f"{TAG}_summary.json"')
assert 'yolo11s.pt' in new and new.count("TAG") >= 7 and "IMGSZ = 1280" in new, "edit failed"
open("/mnt/user-data/folders/paper4/train_yolo11s.py", "w", encoding="utf-8").write(new)
import difflib
for l in difflib.unified_diff(src.splitlines(), new.splitlines(), lineterm="", n=0):
    if l.startswith(("+","-")) and not l.startswith(("+++","---")): print(l)


# %% [cell 30]
import os, csv, json, collections
import numpy as np
from sklearn.metrics import roc_auc_score
R = "/mnt/user-data/folders/paper4/runs"; Y = "/mnt/user-data/folders/paper4/data_clean/yolo_mendeley"
print("y11s files:", sorted(f for f in os.listdir(R) if "y11s1280" in f))
grp = np.load(f"{R}/znsm_hash_sharp.npz", allow_pickle=True)["grp"]
def tau(cal, a):
    k = int(np.floor(a*(len(cal)+1))); return 0.0 if k == 0 else np.sort(cal)[k-1]
def tau_hi(cal, b):
    k = int(np.ceil((1-b)*(len(cal)+1))); return np.inf if k > len(cal) else np.sort(cal)[k-1] + 1e-9
def iou(a, B):
    ax1,ay1,ax2,ay2 = a[0]-a[2]/2, a[1]-a[3]/2, a[0]+a[2]/2, a[1]+a[3]/2
    bx1,by1,bx2,by2 = B[:,0]-B[:,2]/2, B[:,1]-B[:,3]/2, B[:,0]+B[:,2]/2, B[:,1]+B[:,3]/2
    iw = np.clip(np.minimum(ax2,bx2)-np.maximum(ax1,bx1),0,None); ih = np.clip(np.minimum(ay2,by2)-np.maximum(ay1,by1),0,None)
    inter = iw*ih; return inter/(a[2]*a[3]+B[:,2]*B[:,3]-inter+1e-12)
def evaluate(tag):
    sfx = "" if tag == "baseline" else f"_{tag}"
    out = {k: v for k, v in json.load(open(f"{R}/{tag}_summary.json")).items()}
    det = collections.defaultdict(list)
    for r in csv.DictReader(open(f"{R}/scores_mendeley_boxes{sfx}.csv")):
        det[(r["split"], r["image_id"])].append([float(r[k]) for k in ["cx","cy","w","h","conf"]])
    lams = np.linspace(0, 0.6, 601); FNR, src = [], []
    for s in ["val","test"]:
        for f in sorted(os.listdir(f"{Y}/labels/{s}")):
            gt = np.array([list(map(float,l.split()[1:])) for l in open(f"{Y}/labels/{s}/{f}").read().splitlines() if l.strip()]).reshape(-1,4)
            if not len(gt): continue
            D = np.array(det.get((s,f[:-4]), [])).reshape(-1,5)
            cover = np.array([D[iou(g,D[:,:4])>=0.5,4].max() if len(D) and (iou(g,D[:,:4])>=0.5).any() else -1.0 for g in gt])
            FNR.append([np.mean(cover < l) for l in lams]); src.append(np.mean(sorted(D[:,4], reverse=True)[:10]) if len(D) else 0.0)
    FNR = np.array(FNR); src = np.array(src); out["detector_floor_miss"] = float(FNR[:,0].mean())
    rng = np.random.default_rng(0); n = len(FNR); h = n//2
    for a in [0.10, 0.20]:
        real, feas = [], 0
        for _ in range(2000):
            p = rng.permutation(n); c, t = p[:h], p[h:]
            ok = (h/(h+1))*FNR[c].mean(0) + 1/(h+1) <= a
            if ok.any(): feas += 1; j = np.where(ok)[0].max()
            else: j = 0
            real.append(FNR[t,j].mean())
        out[f"crc_miss_a{a}"] = float(np.mean(real)); out[f"crc_feasible_a{a}"] = feas/2000
    z = list(csv.DictReader(open(f"{R}/scores_znsm_images{sfx}.csv")))
    s10 = np.array([np.mean(json.loads(r["top50_conf"])[:10]) if json.loads(r["top50_conf"]) else 0.0 for r in z])
    cat = np.array([r["category"] for r in z]); mic = np.array([r["microscope"] for r in z])
    pos = (cat!="Without_bacilli")&(cat!="Autofocus"); neg = cat=="Without_bacilli"
    for m in ["Microscope-1","Microscope-2","Microscope-3"]:
        k = (pos|neg)&(mic==m); out[f"auroc_{m[-1]}"] = roc_auc_score(pos[k].astype(int), s10[k])
    for a in [0.05, 0.10]:
        t = tau(src, a)
        for m in ["Microscope-1","Microscope-2","Microscope-3"]: out[f"srconly_miss_a{a}_{m[-1]}"] = float(np.mean(s10[pos&(mic==m)] < t))
    rng = np.random.default_rng(1)
    for (a,b) in [(0.05,0.05),(0.10,0.10)]:
        for m in ["Microscope-1","Microscope-2"]:
            P = np.where(pos&(mic==m))[0]; gP = grp[P]; uP = np.unique(gP); Nn = np.where(neg&(mic==m))[0]; gN = grp[Nn]; uN = np.unique(gN)
            acc = collections.defaultdict(list)
            for _ in range(1000):
                cp = rng.choice(uP, 20, replace=False); cn = rng.choice(uN, 20, replace=False)
                lo = tau(np.array([s10[P][gP==g][0] for g in cp]), a); hi = max(tau_hi(np.array([s10[Nn][gN==g][0] for g in cn]), b), lo)
                tp = s10[P][~np.isin(gP,cp)]; tn = s10[Nn][~np.isin(gN,cn)]
                acc["miss"].append(np.mean(tp<lo)); acc["fp"].append(np.mean(tn>=hi))
                acc["refer_pos"].append(np.mean((tp>=lo)&(tp<hi))); acc["refer_neg"].append(np.mean((tn>=lo)&(tn<hi)))
            for k2,v in acc.items(): out[f"sel_a{a}_{m[-1]}_{k2}"] = float(np.mean(v))
    return out
tags = ["baseline", "stainaug", "y11s1280"]
res = {t: evaluate(t) for t in tags}
json.dump(res, open(f"{R}/comparison_3models.json","w"), indent=2)
print(f"{'metric':30s}" + "".join(f"{t:>11s}" for t in tags))
for k in res["y11s1280"]:
    print(f"{k:30s}" + "".join(f"{res[t][k]:11.3f}" for t in tags))


# %% [cell 31]
import os, csv, json, collections
import numpy as np
R = "/mnt/user-data/folders/paper4/runs"; Y = "/mnt/user-data/folders/paper4/data_clean/yolo_mendeley"
grp = np.load(f"{R}/znsm_hash_sharp.npz", allow_pickle=True)["grp"]
def tau(cal, a):
    k = int(np.floor(a*(len(cal)+1))); return 0.0 if k == 0 else np.sort(cal)[k-1]
def tau_hi(cal, b):
    k = int(np.ceil((1-b)*(len(cal)+1))); return np.inf if k > len(cal) else np.sort(cal)[k-1] + 1e-9
tops = collections.defaultdict(list)
for r in csv.DictReader(open(f"{R}/scores_mendeley_boxes.csv")): tops[(r["split"], r["image_id"])].append(float(r["conf"]))
src = []
for s in ["val","test"]:
    for f in sorted(os.listdir(f"{Y}/labels/{s}")):
        if open(f"{Y}/labels/{s}/{f}").read().strip():
            t = sorted(tops.get((s, f[:-4]), []), reverse=True); src.append(np.mean(t[:10]) if t else 0.0)
src = np.array(src)
z = list(csv.DictReader(open(f"{R}/scores_znsm_images.csv")))
s10 = np.array([np.mean(json.loads(r["top50_conf"])[:10]) if json.loads(r["top50_conf"]) else 0.0 for r in z])
cat = np.array([r["category"] for r in z]); mic = np.array([r["microscope"] for r in z])
pos = (cat!="Without_bacilli")&(cat!="Autofocus"); neg = cat=="Without_bacilli"
rows = []
rng = np.random.default_rng(2)
for a in [0.05, 0.10]:
    t0 = tau(src, a)
    for m in ["Microscope-1","Microscope-2","Microscope-3"]:
        P = np.where(pos&(mic==m))[0]; gP = grp[P]; uP = np.unique(gP)
        miss = []
        for _ in range(1000):
            cp = rng.choice(uP, 20, replace=False)
            t = tau(np.array([s10[P][gP==g][rng.integers((gP==g).sum())] for g in cp]), a)
            miss.append(np.mean(s10[P][~np.isin(gP, cp)] < t))
        miss = np.array(miss)
        rows.append(dict(alpha=a, microscope=m, n_pos=int(len(P)), source_only=float(np.mean(s10[P] < t0)),
                         target_mean=float(miss.mean()), target_p05=float(np.quantile(miss,.05)), target_p95=float(np.quantile(miss,.95))))
fig1 = f"/mnt/user-data/folders/paper4/figures"; os.makedirs(fig1, exist_ok=True)
with open(f"{fig1}/fig1_data.csv","w",newline="") as g:
    w = csv.DictWriter(g, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print({k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items()})
# three-way composition (baseline, m=20 each, seed 1 as in comparison_3models)
comp = json.load(open(f"{R}/comparison_3models.json"))["baseline"]
c2 = []
for a in [0.05, 0.10]:
    for m in ["1","2"]:
        k = f"sel_a{a}_{m}_"
        c2.append(dict(alpha=a, microscope=f"Microscope-{m}", pos_missed=comp[k+"miss"], pos_referred=comp[k+"refer_pos"],
                       pos_auto=1-comp[k+"miss"]-comp[k+"refer_pos"], neg_falsepos=comp[k+"fp"], neg_referred=comp[k+"refer_neg"],
                       neg_auto=1-comp[k+"fp"]-comp[k+"refer_neg"]))
with open(f"{fig1}/fig2_data.csv","w",newline="") as g:
    w = csv.DictWriter(g, fieldnames=list(c2[0])); w.writeheader(); w.writerows(c2)
for r in c2: print({k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items()})
print("negative fields M1/M2:", len(set(grp[neg&(mic=='Microscope-1')])), len(set(grp[neg&(mic=='Microscope-2')])))


# %% [cell 32]
import os, csv
import numpy as np
try:  # load Claude Science's figure helpers
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
    apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
apply_figure_style(sizes=(9, 8, 7))
D = "/mnt/user-data/folders/paper4/figures"
r1 = list(csv.DictReader(open(f"{D}/fig1_data.csv")))
# Shows: Fig 1: dot plot, microscope across, share of positive images missed up, source-only vs target-calibrated threshold, alpha 0.05 and 0.10 panels. Source-only misses 0.35-0.57; target-calibrated 0.021-0.085.
# Methods: fig1_transfer.png
# 1. Baseline YOLO11n scores; image score = mean of the ten highest detection confidences; autofocus frames excluded.
# 2. Source-only: class-conditional conformal lower threshold from 249 positive Mendeley images, applied unchanged to each ZNSM-iDB microscope.
# 3. Target-calibrated: threshold from 20 positive images of the target microscope (one per field), tested on positives from the other fields.
# 4. 1,000 random draws; dot = mean miss rate, whisker = 5th-95th percentile across draws; dashed line = target alpha.
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
fig.subplots_adjust(wspace=0.06)
x = np.arange(3); names = ["Microscope 1", "Microscope 2", "Microscope 3"]
for ax, a, L in zip(axes, ["0.05", "0.1"], "ab"):
    rr = [r for r in r1 if r["alpha"] == a]
    so = [float(r["source_only"]) for r in rr]; tm = np.array([float(r["target_mean"]) for r in rr])
    lo = np.array([float(r["target_p05"]) for r in rr]); hi = np.array([float(r["target_p95"]) for r in rr])
    ax.axhline(float(a), color="#6B6B6B", ls="--", lw=0.8)
    ax.text(2.45, float(a) + 0.012, f"target α = {float(a):.2f}", color="#6B6B6B", fontsize=7, ha="right", va="bottom")
    ax.scatter(x - 0.12, so, s=34, facecolor="white", edgecolor="#B2182B", lw=1.4, marker="o", zorder=3, label="Calibrated on source (Mendeley)")
    ax.errorbar(x + 0.12, tm, yerr=[tm - lo, hi - tm], fmt="s", ms=5, color="#2166AC", lw=1.1, capsize=2, zorder=3,
                label="Calibrated on 20 target images")
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_xlim(-0.5, 2.5); ax.set_ylim(0, 0.62)
    ax.set_title(f"Target miss rate α = {float(a):.2f}", loc="left")
    panel_letter(ax, L, dx=-0.16 if L == "a" else -0.05)
axes[0].set_ylabel("Positive images missed")
goodness_arrow(axes[0], "lower = better", loc="upper left")
axes[1].legend(loc="upper right", frameon=False, fontsize=8, handletextpad=0.4)
fig.savefig(f"{D}/fig1_transfer.png")
check_figure(fig, f"{D}/fig1_transfer.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

r2 = list(csv.DictReader(open(f"{D}/fig2_data.csv")))
# Shows: Fig 2: stacked horizontal bars, share of images across, positives and negatives of microscopes 1 and 2, three-way rule at alpha=beta 0.05 and 0.10. Negatives referred 40-70%; errors 2.6-9.9%.
# Methods: fig2_threeway.png
# 1. Baseline YOLO11n, image score = mean of top-10 detection confidences; autofocus excluded.
# 2. Lower threshold from 20 positive and upper threshold from 20 negative target images (distinct fields), class-conditional conformal.
# 3. Score below lower threshold = negative, at or above upper = positive, otherwise referred to a microscopist.
# 4. Bars = mean share over 1,000 draws of calibration fields, evaluated on fields not used for calibration.
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
fig.subplots_adjust(wspace=0.06)
labels = ["Microscope 1, positives", "Microscope 1, negatives", "Microscope 2, positives", "Microscope 2, negatives"]
C_OK, C_REF, C_ERR = "#2166AC", "#BDBDBD", "#D6604D"
for ax, a, L in zip(axes, ["0.05", "0.1"], "ab"):
    rr = {r["microscope"]: r for r in r2 if r["alpha"] == a}
    segs = []
    for m in ["Microscope-1", "Microscope-2"]:
        r = rr[m]
        segs.append((float(r["pos_auto"]), float(r["pos_referred"]), float(r["pos_missed"])))
        segs.append((float(r["neg_auto"]), float(r["neg_referred"]), float(r["neg_falsepos"])))
    y = np.arange(4)[::-1]
    for yi, (ok, ref, err) in zip(y, segs):
        ax.barh(yi, ok, color=C_OK, height=0.62)
        ax.barh(yi, ref, left=ok, color=C_REF, height=0.62)
        ax.barh(yi, err, left=ok + ref, color=C_ERR, height=0.62, hatch="////", edgecolor="white", lw=0)
        ax.text(ok / 2, yi, f"{ok*100:.0f}%", ha="center", va="center", color="white", fontsize=7)
        ax.text(ok + ref / 2, yi, f"{ref*100:.0f}%", ha="center", va="center", color="black", fontsize=7)
    ax.set_yticks(y); ax.set_yticklabels(labels); ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(["0", "25", "50", "75", "100"])
    ax.set_xlabel("Share of images (%)")
    ax.set_title(f"α = β = {float(a):.2f}", loc="left")
    panel_letter(ax, L, dx=-0.62 if L == "a" else -0.05)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=C_OK, label="Decided automatically, correct"), Patch(color=C_REF, label="Referred to microscopist"),
                    Patch(facecolor=C_ERR, hatch="////", edgecolor="white", label="Decided automatically, wrong")],
           loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.55, -0.12))
fig.savefig(f"{D}/fig2_threeway.png")
check_figure(fig, f"{D}/fig2_threeway.png", final_width_in=7.2, min_pt=7)
plt.close(fig)


# %% [cell 33]
import os, csv
import numpy as np
try:
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
    apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
apply_figure_style(sizes=(9, 8, 7))
D = "/mnt/user-data/folders/paper4/figures"
r1 = list(csv.DictReader(open(f"{D}/fig1_data.csv")))
# Shows: Fig 1: dot plot, microscope across, share of positive images missed up, source-only vs target-calibrated threshold, alpha 0.05 and 0.10 panels. Source-only misses 0.35-0.57; target-calibrated 0.021-0.085.
# Changed: legend moved below the panels, off the data.
# Methods: fig1_transfer.png
# 1. Baseline YOLO11n scores; image score = mean of the ten highest detection confidences; autofocus frames excluded.
# 2. Source-only: class-conditional conformal lower threshold from 249 positive Mendeley images, applied unchanged to each ZNSM-iDB microscope.
# 3. Target-calibrated: threshold from 20 positive images of the target microscope (one per field), tested on positives from the other fields.
# 4. 1,000 random draws; dot = mean miss rate, whisker = 5th-95th percentile across draws; dashed line = target alpha.
fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8), sharey=True)
fig.subplots_adjust(wspace=0.06)
x = np.arange(3); names = ["Microscope 1", "Microscope 2", "Microscope 3"]
for ax, a, L in zip(axes, ["0.05", "0.1"], "ab"):
    rr = [r for r in r1 if r["alpha"] == a]
    so = [float(r["source_only"]) for r in rr]; tm = np.array([float(r["target_mean"]) for r in rr])
    lo = np.array([float(r["target_p05"]) for r in rr]); hi = np.array([float(r["target_p95"]) for r in rr])
    ax.axhline(float(a), color="#6B6B6B", ls="--", lw=0.8)
    ax.text(2.45, float(a) + 0.012, f"target α = {float(a):.2f}", color="#6B6B6B", fontsize=7, ha="right", va="bottom")
    ax.scatter(x - 0.12, so, s=34, facecolor="white", edgecolor="#B2182B", lw=1.4, marker="o", zorder=3)
    ax.errorbar(x + 0.12, tm, yerr=[tm - lo, hi - tm], fmt="s", ms=5, color="#2166AC", lw=1.1, capsize=2, zorder=3)
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_xlim(-0.5, 2.5); ax.set_ylim(0, 0.62)
    ax.set_title(f"Target miss rate α = {float(a):.2f}", loc="left")
    panel_letter(ax, L, dx=-0.16 if L == "a" else -0.05)
axes[0].set_ylabel("Positive images missed")
goodness_arrow(axes[0], "lower = better", loc="upper left")
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec="#B2182B", mew=1.4, ms=6, label="Threshold calibrated on source (Mendeley)"),
                    Line2D([], [], marker="s", ls="-", color="#2166AC", ms=5, label="Threshold calibrated on 20 target images (5th–95th pct.)")],
           loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.1))
fig.savefig(f"{D}/fig1_transfer.png")
check_figure(fig, f"{D}/fig1_transfer.png", final_width_in=7.2, min_pt=7)
plt.close(fig)

r2 = list(csv.DictReader(open(f"{D}/fig2_data.csv")))
# Shows: Fig 2: stacked horizontal bars, share of images across, positives and negatives of microscopes 1 and 2, three-way rule at alpha=beta 0.05 and 0.10. Negatives referred 40-70%; errors 2.6-9.9%.
# Changed: shorter two-line row labels so the figure fits a page width.
# Methods: fig2_threeway.png
# 1. Baseline YOLO11n, image score = mean of top-10 detection confidences; autofocus excluded.
# 2. Lower threshold from 20 positive and upper threshold from 20 negative target images (distinct fields), class-conditional conformal.
# 3. Score below lower threshold = negative, at or above upper = positive, otherwise referred to a microscopist.
# 4. Bars = mean share over 1,000 draws of calibration fields, evaluated on fields not used for calibration.
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
fig.subplots_adjust(wspace=0.06)
labels = ["Microscope 1\npositive images", "Microscope 1\nnegative images", "Microscope 2\npositive images", "Microscope 2\nnegative images"]
C_OK, C_REF, C_ERR = "#2166AC", "#BDBDBD", "#D6604D"
for ax, a, L in zip(axes, ["0.05", "0.1"], "ab"):
    rr = {r["microscope"]: r for r in r2 if r["alpha"] == a}
    segs = []
    for m in ["Microscope-1", "Microscope-2"]:
        r = rr[m]
        segs.append((float(r["pos_auto"]), float(r["pos_referred"]), float(r["pos_missed"])))
        segs.append((float(r["neg_auto"]), float(r["neg_referred"]), float(r["neg_falsepos"])))
    y = np.arange(4)[::-1]
    for yi, (ok, ref, err) in zip(y, segs):
        ax.barh(yi, ok, color=C_OK, height=0.62)
        ax.barh(yi, ref, left=ok, color=C_REF, height=0.62)
        ax.barh(yi, err, left=ok + ref, color=C_ERR, height=0.62, hatch="////", edgecolor="white", lw=0)
        ax.text(ok / 2, yi, f"{ok*100:.0f}%", ha="center", va="center", color="white", fontsize=7)
        ax.text(ok + ref / 2, yi, f"{ref*100:.0f}%", ha="center", va="center", color="black", fontsize=7)
    ax.set_yticks(y); ax.set_yticklabels(labels); ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(["0", "25", "50", "75", "100"])
    ax.set_xlabel("Share of images (%)")
    ax.set_title(f"α = β = {float(a):.2f}", loc="left")
    panel_letter(ax, L, dx=-0.42 if L == "a" else -0.05)
fig.legend(handles=[Patch(color=C_OK, label="Decided automatically, correct"), Patch(color=C_REF, label="Referred to microscopist"),
                    Patch(facecolor=C_ERR, hatch="////", edgecolor="white", label="Decided automatically, wrong")],
           loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.55, -0.14))
fig.savefig(f"{D}/fig2_threeway.png")
check_figure(fig, f"{D}/fig2_threeway.png", final_width_in=7.2, min_pt=7)
plt.close(fig)


# %% [cell 34]
import os, csv
import numpy as np
try:
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
    apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
apply_figure_style(sizes=(9, 8, 7))
D = "/mnt/user-data/folders/paper4/figures"
r2 = list(csv.DictReader(open(f"{D}/fig2_data.csv")))
# Shows: Fig 2: stacked horizontal bars, share of images across, positives and negatives of microscopes 1 and 2, three-way rule at alpha=beta 0.05 and 0.10. Negatives referred 40-70%; errors 2.6-9.9%.
# Changed: more space between panels so the 100 and 0 tick labels no longer touch.
# Methods: fig2_threeway.png
# 1. Baseline YOLO11n, image score = mean of top-10 detection confidences; autofocus excluded.
# 2. Lower threshold from 20 positive and upper threshold from 20 negative target images (distinct fields), class-conditional conformal.
# 3. Score below lower threshold = negative, at or above upper = positive, otherwise referred to a microscopist.
# 4. Bars = mean share over 1,000 draws of calibration fields, evaluated on fields not used for calibration.
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
fig.subplots_adjust(wspace=0.14)
labels = ["Microscope 1\npositive images", "Microscope 1\nnegative images", "Microscope 2\npositive images", "Microscope 2\nnegative images"]
C_OK, C_REF, C_ERR = "#2166AC", "#BDBDBD", "#D6604D"
for ax, a, L in zip(axes, ["0.05", "0.1"], "ab"):
    rr = {r["microscope"]: r for r in r2 if r["alpha"] == a}
    segs = []
    for m in ["Microscope-1", "Microscope-2"]:
        r = rr[m]
        segs.append((float(r["pos_auto"]), float(r["pos_referred"]), float(r["pos_missed"])))
        segs.append((float(r["neg_auto"]), float(r["neg_referred"]), float(r["neg_falsepos"])))
    y = np.arange(4)[::-1]
    for yi, (ok, ref, err) in zip(y, segs):
        ax.barh(yi, ok, color=C_OK, height=0.62)
        ax.barh(yi, ref, left=ok, color=C_REF, height=0.62)
        ax.barh(yi, err, left=ok + ref, color=C_ERR, height=0.62, hatch="////", edgecolor="white", lw=0)
        ax.text(ok / 2, yi, f"{ok*100:.0f}%", ha="center", va="center", color="white", fontsize=7)
        ax.text(ok + ref / 2, yi, f"{ref*100:.0f}%", ha="center", va="center", color="black", fontsize=7)
    ax.set_yticks(y); ax.set_yticklabels(labels); ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(["0", "25", "50", "75", "100"])
    ax.set_xlabel("Share of images (%)")
    ax.set_title(f"α = β = {float(a):.2f}", loc="left")
    panel_letter(ax, L, dx=-0.42 if L == "a" else -0.05)
fig.legend(handles=[Patch(color=C_OK, label="Decided automatically, correct"), Patch(color=C_REF, label="Referred to microscopist"),
                    Patch(facecolor=C_ERR, hatch="////", edgecolor="white", label="Decided automatically, wrong")],
           loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.55, -0.14))
fig.savefig(f"{D}/fig2_threeway.png")
check_figure(fig, f"{D}/fig2_threeway.png", final_width_in=7.2, min_pt=7)
plt.close(fig)


# %% [cell 35]
import os, glob, re, json, csv
B="/mnt/user-data/folders/paper4"
print(sorted(os.listdir(B)))
print(sorted(os.listdir(B+"/runs")))
for f in glob.glob(B+"/*.py"):
    s=open(f,encoding="utf-8",errors="ignore").read()
    hits=[l.strip() for l in s.splitlines() if re.search(r"N_SPLIT|n_rep|N_REP|n_draw|N_DRAW|range\(\s*(1000|2000|500)|m\s*=\s*20|M_CAL|seed",l)]
    print("==",os.path.basename(f),hits[:12])


# %% [cell 36]
print(json.dumps(json.load(open(B+"/runs/comparison_3models.json")),indent=0)[:2500])
for f in ["transfer_results.csv","selective_results.csv"]:
    r=list(csv.DictReader(open(B+"/runs/"+f))); print("==",f,len(r)); print(r[0].keys())
    for x in r[:14]: print(x)
z=np.load(B+"/runs/crc_mendeley_curves.npz") if 'np' in dir() else None
import numpy as np
z=np.load(B+"/runs/crc_mendeley_curves.npz"); print({k:z[k].shape for k in z.files})


# %% [cell 37]
import zipfile, re
x=zipfile.ZipFile(B+"/Methods_paper4.docx").read("word/document.xml").decode()
t=re.sub(r"<w:p[ >].*?</w:p>",lambda m: re.sub(r"<[^>]+>","",m.group(0))+"\n",x)
t=re.sub(r"<[^>]+>","",t)
for kw in ["split","draw","repeat","1,000","2,000","Hayear","Optilab","distance","most","20 ","sensitiv","specific"]:
    for l in t.splitlines():
        if kw in l: print(kw,"|",l[:400]); 


# %% [cell 38]
import csv, os, collections
B="/mnt/user-data/folders/paper4"
mt=list(csv.DictReader(open(B+"/data_clean/master_table.csv")))
print(mt[0].keys()); print(mt[0]); print(mt[-1])
print(collections.Counter((r.get('source'),r.get('category'),r.get('microscope')) for r in mt).most_common(30))
print(os.listdir(B+"/dataset/ZNSMiDB (2)")[:30])


# %% [cell 39]
z=[r for r in mt if r['source']=='znsm']
print(z[0]); print(collections.Counter((r['category'],r['device']) for r in z))


# %% [cell 40]
import os, glob
from PIL import Image
print(os.listdir(B+"/data_clean/mendeley"))
print(glob.glob(B+"/data_clean/mendeley/labels/*")[:3])
men=[r for r in mt if r['source']=='mendeley']
print(collections.Counter(r['background'] for r in men))
g=collections.defaultdict(list)
for r in men:
    if not r['dup_group'].startswith('u'): g[r['dup_group']].append(r)
pairs=[v for v in g.values() if len(v)==2 and v[0]['n_bacilli']!=v[1]['n_bacilli'] and v[0]['path'].endswith('.jpg') and v[1]['path'].endswith('.jpg')]
print(len(pairs)); 
for v in pairs[:6]: print([(r['image_id'],r['n_bacilli'],r['split'],r['device']) for r in v])


# %% [cell 41]
import os
try:
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
    apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
apply_figure_style(sizes=(9, 8, 7))
DC=B+"/data_clean/"
def pick(bg):
    for r in sorted(men,key=lambda r:r['image_id']):
        if r['background']==bg and r['dup_group'].startswith('u') and r['path'].endswith('.jpg') and 5<=int(r['n_bacilli'])<=15: return r
byid={r['image_id']:r for r in men}
mrows=[pick('Yellowish'),pick('Purplish/Pinkish'),byid['sputum_train_0037'],byid['sputum_test_0068']]
def boxes(r):
    lp=DC+r['path'].replace('images','labels').rsplit('.',1)[0]+'.txt'
    return [list(map(float,l.split()[1:5])) for l in open(lp) if l.strip()]
cats=[('Single_or_few','Positive: single or few'),('Overlapping','Positive: overlapping'),('Without_bacilli','Negative'),('Autofocus','Autofocus series')]
def zpath(cat,m):
    d=f"{B}/dataset/ZNSMiDB (2)/{cat}_Microscope-{m}_set1" if cat=='Autofocus' else f"{B}/dataset/ZNSMiDB (2)/{cat}_Microscope-{m}"
    if not os.path.isdir(d):
        d=sorted(glob.glob(f"{B}/dataset/ZNSMiDB (2)/{cat}_Microscope-{m}*"))[0]
    f=sorted(f for f in os.listdir(d) if f.lower().endswith(('.jpg','.png','.jpeg','.bmp','.tif')))[0]
    return d+"/"+f
print([r['image_id']+':'+r['n_bacilli'] for r in mrows])
print([os.path.relpath(zpath(c,m),B) for c,_ in cats for m in (1,2,3)])


# %% [cell 42]
os.makedirs(B+"/figures",exist_ok=True)
def load(p, maxw=900):
    im=Image.open(p).convert("RGB"); w,h=im.size
    tw,th=(w, round(w*3/4)) if h>=w*3/4 else (round(h*4/3), h)
    l,t=(w-tw)//2,(h-th)//2
    crop=(l,t,l+tw,t+th); im=im.crop(crop)
    s=maxw/tw; return im.resize((maxw,round(th*s)),Image.LANCZOS), crop, s
# Shows: Fig 1: example fields. Row a: Mendeley source fields with annotated bacilli boxes, incl. one duplicated field under two camera labels (14 vs 7 boxes). Grid b: ZNSM-iDB microscopes 1-3 by category.
# Methods: fig0_data_examples.png
# 1. Mendeley: first unique JPEG field (by image id) with 5-15 boxes on yellowish and on purplish/pinkish background; one near-duplicate pair (dHash) from the audit.
# 2. Ground-truth boxes drawn from the cleaned YOLO labels.
# 3. ZNSM-iDB: first file (by name) of the first folder of each category and microscope; image-level labels only, no boxes.
# 4. Each field centre-cropped to 4:3 and shown without other processing.
fig=plt.figure(figsize=(7.2,6.55))
gs=fig.add_gridspec(5,4,height_ratios=[1,0.13,1,1,1],left=0.075,right=0.995,top=0.955,bottom=0.005,wspace=0.04,hspace=0.12)
mtitles=["Yellowish background","Purplish/pinkish background","Duplicate field, copy 1","Duplicate field, copy 2"]
for j,r in enumerate(mrows):
    ax=fig.add_subplot(gs[0,j]); im,crop,s=load(DC+r['path']); ax.imshow(im); ax.set_axis_off()
    W,H=int(r['width']),int(r['height'])
    for cx,cy,bw,bh in boxes(r):
        x0=(cx-bw/2)*W-crop[0]; y0=(cy-bh/2)*H-crop[1]
        ax.add_patch(Rectangle((x0*s,y0*s),bw*W*s,bh*H*s,fill=False,ec="#00E5FF",lw=0.9))
    sub=f"{r['split']} split, labelled {r['device']}; {r['n_bacilli']} boxes" if j>=2 else f"{r['n_bacilli']} boxes"
    ax.set_title(mtitles[j]+"\n"+sub,fontsize=7,loc="left",pad=2)
    if j==0: panel_letter(ax,"a",dx=-0.2,dy=1.18)
for j,(cat,lab) in enumerate(cats):
    for i,m in enumerate((1,2,3)):
        ax=fig.add_subplot(gs[2+i,j]); im,_,_=load(zpath(cat,m)); ax.imshow(im)
        ax.set_xticks([]); ax.set_yticks([]); set_frame(ax,"none")
        if i==0: ax.set_title(lab,fontsize=8,loc="left",pad=2)
        if j==0:
            ax.set_ylabel(f"Microscope {m}",fontsize=8)
            if i==0: panel_letter(ax,"b",dx=-0.2,dy=1.12)
fig.text(0.075,0.985,"Source: Mendeley ZN dataset (boxes: annotated bacilli)",fontsize=9,va="top")
fig.text(0.075,0.735,"Target: ZNSM-iDB, three microscopes (image-level labels)",fontsize=9,va="top")
fig.savefig(B+"/figures/fig0_data_examples.png")
check_figure(fig,B+"/figures/fig0_data_examples.png",final_width_in=7.2,min_pt=7)
plt.close(fig)


# %% [cell 43]
# Shows: Fig 1: example fields. Row a: Mendeley source fields with annotated bacilli boxes, incl. one duplicated field under two camera labels and splits (14 vs 7 boxes). Grid b: ZNSM-iDB microscopes 1-3 by category.
# Changed: shorter tile titles and more room for the row header, so no text overlaps.
# Methods: fig0_data_examples.png
# 1. Mendeley: first unique JPEG field (by image id) with 5-15 boxes on yellowish and on purplish/pinkish background; one near-duplicate pair (dHash) from the audit.
# 2. Ground-truth boxes drawn from the cleaned YOLO labels.
# 3. ZNSM-iDB: first file (by name) of the first folder of each category and microscope; image-level labels only, no boxes.
# 4. Each field centre-cropped to 4:3 and shown without other processing.
fig=plt.figure(figsize=(7.2,6.7))
gs=fig.add_gridspec(5,4,height_ratios=[1,0.16,1,1,1],left=0.075,right=0.995,top=0.925,bottom=0.005,wspace=0.04,hspace=0.12)
mtitles=["Yellowish background","Purplish/pinkish background","Same field, copy 1","Same field, copy 2"]
for j,r in enumerate(mrows):
    ax=fig.add_subplot(gs[0,j]); im,crop,s=load(DC+r['path']); ax.imshow(im); ax.set_axis_off()
    W,H=int(r['width']),int(r['height'])
    for cx,cy,bw,bh in boxes(r):
        x0=(cx-bw/2)*W-crop[0]; y0=(cy-bh/2)*H-crop[1]
        ax.add_patch(Rectangle((x0*s,y0*s),bw*W*s,bh*H*s,fill=False,ec="#00E5FF",lw=0.9))
    sub=f"{r['split']} · {r['device']} · {r['n_bacilli']} boxes" if j>=2 else f"{r['n_bacilli']} boxes"
    ax.set_title(mtitles[j]+"\n"+sub,fontsize=7,loc="left",pad=2)
    if j==0: panel_letter(ax,"a",dx=-0.2,dy=1.2)
for j,(cat,lab) in enumerate(cats):
    for i,m in enumerate((1,2,3)):
        ax=fig.add_subplot(gs[2+i,j]); im,_,_=load(zpath(cat,m)); ax.imshow(im)
        ax.set_xticks([]); ax.set_yticks([]); set_frame(ax,"none")
        if i==0: ax.set_title(lab,fontsize=8,loc="left",pad=2)
        if j==0:
            ax.set_ylabel(f"Microscope {m}",fontsize=8)
            if i==0: panel_letter(ax,"b",dx=-0.2,dy=1.12)
fig.text(0.075,0.998,"Source: Mendeley ZN dataset (boxes: annotated bacilli)",fontsize=9,va="top")
fig.text(0.075,0.722,"Target: ZNSM-iDB, three microscopes (image-level labels)",fontsize=9,va="top")
fig.savefig(B+"/figures/fig0_data_examples.png")
check_figure(fig,B+"/figures/fig0_data_examples.png",final_width_in=7.2,min_pt=7)
plt.close(fig)


# %% [cell 44]
import hashlib
a=zpath('Overlapping',1); b=zpath('Without_bacilli',1)
print(os.path.relpath(a,B), os.path.relpath(b,B))
ha=hashlib.md5(open(a,'rb').read()).hexdigest(); hb=hashlib.md5(open(b,'rb').read()).hexdigest(); print(ha==hb)
d=np.asarray(Image.open(a).convert('L'),float)-np.asarray(Image.open(b).convert('L'),float); print(np.abs(d).mean())
hs=np.load(B+"/runs/znsm_hash_sharp.npz",allow_pickle=True); print(hs.files, [hs[k].shape for k in hs.files])


# %% [cell 45]
md={}
for r in z:
    p=os.path.normpath(B+"/data_clean/"+r['path'])
    md[r['image_id']]=hashlib.md5(open(p,'rb').read()).hexdigest()
byh=collections.defaultdict(list)
for r in z: byh[md[r['image_id']]].append(r)
neg_conf=collections.Counter(); multi=0
for h,v in byh.items():
    cs={x['category'] for x in v}
    if len(v)>1: multi+=1
    if 'Without_bacilli' in cs and len(cs)>1:
        for x in v:
            if x['category']=='Without_bacilli': neg_conf[(x['device'],tuple(sorted(cs-{'Without_bacilli'})))]+=1
print("hashes with >1 file:",multi)
print(neg_conf)
negs=collections.Counter(r['device'] for r in z if r['category']=='Without_bacilli' and len({x['category'] for x in byh[md[r['image_id']]]})>1)
print("negative files whose bytes also appear in a positive folder:",negs)
# also via dHash groups
grp=dict(zip([str(f) for f in hs['files']],hs['grp'])); print(list(grp.items())[:2])


# %% [cell 46]
print('md' in globals(), len(md) if 'md' in globals() else None)
zs=list(csv.DictReader(open(B+"/runs/scores_znsm_images.csv")))
print(len(zs)); print(zs[0]); 
print(collections.Counter((r['category'],r['microscope'],r['positive']) for r in zs))
hs_files=[str(f) for f in hs['files']][:3]; print(hs_files, hs['grp'][:3], hs['sharp'][:3])


# %% [cell 47]
import ast
def auroc(pos,neg):
    pos=np.asarray(pos);neg=np.asarray(neg)
    return ((pos[:,None]>neg[None,:]).sum()+0.5*(pos[:,None]==neg[None,:]).sum())/(len(pos)*len(neg))
def top_list(r): return sorted(ast.literal_eval(r['top50_conf']) if r['top50_conf'] else [],reverse=True)
def sc_pad(l,k=10): return float(np.sum(l[:k])/k)
def sc_nopad(l,k=10): return float(np.mean(l[:k])) if l else 0.0
for name,f in [("pad",sc_pad),("nopad",sc_nopad)]:
    out=[]
    for m in (1,2,3):
        rr=[r for r in zs if r['microscope']==f"Microscope-{m}" and r['category']!='Autofocus']
        p=[f(top_list(r)) for r in rr if r['positive']=='1']; n=[f(top_list(r)) for r in rr if r['positive']=='0']
        out.append(round(auroc(p,n),4))
    print(name,out)


# %% [cell 48]
crc=np.load(B+"/runs/crc_mendeley_curves.npz",allow_pickle=True); ids249=[str(i) for i in crc['ids']]
def men_scores(tag=""):
    d=collections.defaultdict(list)
    for r in csv.DictReader(open(B+f"/runs/scores_mendeley_boxes{tag}.csv")): d[r['image_id']].append(float(r['conf']))
    return np.array([sc_nopad(sorted(d.get(i,[]),reverse=True)) for i in ids249])
def tau_lo(s,a): s=np.sort(s); k=int(np.floor(a*(len(s)+1))); return s[k-1] if k>=1 else -np.inf
sm=men_scores()
for a in (0.05,0.1):
    t=tau_lo(sm,a); res=[]
    for m in (1,2,3):
        p=np.array([sc_nopad(top_list(r)) for r in zs if r['microscope']==f"Microscope-{m}" and r['category'] not in('Autofocus','Without_bacilli')])
        res.append(round((p<t).mean(),4))
    print(a, round(t,4), res, len(p))


# %% [cell 49]
key=lambda r: r['folder']+"/"+r['file']
G=dict(zip([str(f) for f in hs['files']],hs['grp'].tolist()))
zmd={}
for r in z:
    k=r['path'].split("ZNSMiDB (2)/")[1]; zmd[k]=hashlib.md5(open(os.path.normpath(B+"/data_clean/"+r['path']),'rb').read()).hexdigest()
print(len(G),len(zmd), set(G)==set(zmd), set(map(key,zs))==set(G))
# md5-identical files in same dHash group?
bym=collections.defaultdict(set)
for k,h in zmd.items(): bym[h].add(G[k])
print("md5 sets spanning >1 dHash group:",sum(len(v)>1 for v in bym.values()))
# union-find over dHash group + md5
par={}
def f(x):
    while par.setdefault(x,x)!=x: par[x]=par[par[x]]; x=par[x]
    return x
for k in G: par.setdefault(k,k)
for k in G: par[f(k)]=f(("g",G[k])) if False else par[f(k)]
import itertools
def u(a,b): a,b=f(a),f(b); 
for k in G:
    a,b=f(k),f(("g",G[k])); 
    if a!=b: par[a]=b
for h,ks in collections.defaultdict(list,{}).items(): pass
byh2=collections.defaultdict(list)
for k,h in zmd.items(): byh2[h].append(k)
for ks in byh2.values():
    for k in ks[1:]:
        a,b=f(ks[0]),f(k)
        if a!=b: par[a]=b
row={key(r):r for r in zs}
fld={k:f(k) for k in G}
comp=collections.defaultdict(list)
for k,c in fld.items(): comp[c].append(k)
print("fields:",len(comp))
span=sum(len({row[k]['microscope'] for k in v})>1 for v in comp.values()); print("fields spanning microscopes:",span)
conf=set()
for c,v in comp.items():
    labs={row[k]['positive'] for k in v}
    if labs=={'0','1'}: conf.add(c)
print("conflicting fields:",len(conf))
for m in (1,2,3):
    M=f"Microscope-{m}"
    neg=[k for k in G if row[k]['microscope']==M and row[k]['positive']=='0']
    pos=[k for k in G if row[k]['microscope']==M and row[k]['positive']=='1' and row[k]['category']!='Autofocus']
    print(M,"neg files",len(neg),"in conflict",sum(fld[k] in conf for k in neg),
          "| clean neg files",sum(fld[k] not in conf for k in neg),"clean neg fields",len({fld[k] for k in neg if fld[k] not in conf}),
          "| pos files",len(pos),"in conflict",sum(fld[k] in conf for k in pos),"clean pos fields",len({fld[k] for k in pos if fld[k] not in conf}),"clean pos files",sum(fld[k] not in conf for k in pos))


# %% [cell 50]
def small(k):
    p=os.path.normpath(B+"/dataset/ZNSMiDB (2)/"+k); return np.asarray(Image.open(p).convert('L').resize((160,120)),float)
cache={}
def S(k):
    if k not in cache: cache[k]=small(k)
    return cache[k]
res=[]
for m in (1,2,3):
    M=f"Microscope-{m}"
    for k in G:
        r=row[k]
        if r['microscope']==M and r['positive']=='0' and fld[k] in conf:
            ps=[q for q in comp[fld[k]] if row[q]['positive']=='1']
            same=[q for q in ps if zmd[q]==zmd[k]]
            d=min(np.abs(S(k)-S(q)).mean() for q in ps)
            res.append((M,k,len(same)>0,round(d,2)))
for M in ("Microscope-1","Microscope-2","Microscope-3"):
    rr=[x for x in res if x[0]==M]
    print(M,len(rr),"byte-identical:",sum(x[2] for x in rr),"min pixel MAD of non-identical:",sorted(x[3] for x in rr if not x[2])[:12], "max:",max([x[3] for x in rr if not x[2]],default=None))


# %% [cell 51]
rng=np.random.default_rng(0)
for m in (2,3):
    M=f"Microscope-{m}"; ks=[k for k in G if row[k]['microscope']==M and row[k]['category']!='Autofocus']
    d=[]
    while len(d)<200:
        a,b=rng.choice(len(ks),2,replace=False)
        if fld[ks[a]]!=fld[ks[b]]: d.append(np.abs(S(ks[a])-S(ks[b])).mean())
    print(M,"unrelated-pair MAD percentiles 1/5/50:",np.percentile(d,[1,5,50]).round(2))
# montage of pairs for eye check
sel=[x for x in res if not x[2]]
sel=sorted(sel,key=lambda x:x[3]); picks=[sel[0],sel[len(sel)//2],sel[-1]]+[x for x in sel if x[0]=="Microscope-2"][-1:]
fig,ax=plt.subplots(len(picks),2,figsize=(6,2.3*len(picks)))
for i,(M,k,_,dd) in enumerate(picks):
    ps=[q for q in comp[fld[k]] if row[q]['positive']=='1']; q=min(ps,key=lambda q:np.abs(S(k)-S(q)).mean())
    for j,(kk,lab) in enumerate([(k,"negative"),(q,"positive: "+row[q]['category'])]):
        ax[i,j].imshow(Image.open(os.path.normpath(B+"/dataset/ZNSMiDB (2)/"+kk))); ax[i,j].set_axis_off(); ax[i,j].set_title(f"{M} {lab}\n{kk.split('/')[0][-22:]}/{kk.split('/')[1]} MAD {dd}",fontsize=6)
fig.savefig(os.environ.get("CS_WORKDIR",".")+"/.cache/conflict_pairs.png",dpi=110); plt.close(fig)


# %% [cell 52]
m2=sorted([x for x in res if x[0]=="Microscope-2" and not x[2]],key=lambda x:x[3])[:3]
neg3=[k for k in G if row[k]['microscope']=="Microscope-3" and row[k]['positive']=='0']
D=np.array([[np.abs(S(a)-S(b)).mean() for b in neg3] for a in neg3]); iu=np.triu_indices(len(neg3),1)
print("M3 negatives pairwise MAD pct 1/25/50/75/99:",np.percentile(D[iu],[1,25,50,75,99]).round(2), "n md5 unique:",len({zmd[k] for k in neg3}))
neg2=[k for k in G if row[k]['microscope']=="Microscope-2" and row[k]['positive']=='0']
print("M2 neg md5 unique:",len({zmd[k] for k in neg2}),"M1:",len({zmd[k] for k in G if row[k]['microscope']=="Microscope-1" and row[k]['positive']=='0'}))
sel2=m2+[(None,neg3[0],None,None),(None,neg3[int(np.argmax(D[0]))],None,None)]
fig,ax=plt.subplots(len(m2)+1,2,figsize=(6,2.3*(len(m2)+1)))
for i,(M,k,_,dd) in enumerate(m2):
    ps=[q for q in comp[fld[k]] if row[q]['positive']=='1']; q=min(ps,key=lambda q:np.abs(S(k)-S(q)).mean())
    for j,kk in enumerate((k,q)):
        ax[i,j].imshow(Image.open(os.path.normpath(B+"/dataset/ZNSMiDB (2)/"+kk))); ax[i,j].set_axis_off(); ax[i,j].set_title(f"{kk[-40:]} MAD {dd}",fontsize=6)
j2=int(np.argmax(D[0]))
for j,kk in enumerate((neg3[0],neg3[j2])):
    ax[-1,j].imshow(Image.open(os.path.normpath(B+"/dataset/ZNSMiDB (2)/"+kk))); ax[-1,j].set_axis_off(); ax[-1,j].set_title(f"M3 neg {kk[-28:]} MAD {D[0,j2]:.1f}",fontsize=6)
fig.savefig(os.environ.get("CS_WORKDIR",".")+"/.cache/conflict_pairs2.png",dpi=110); plt.close(fig)


# %% [cell 53]
def zscores(tag=""):
    return {r['folder']+"/"+r['file']: sc_nopad(top_list(r)) for r in csv.DictReader(open(B+f"/runs/scores_znsm_images{tag}.csv"))}
def build_sets(M, grouping, drop_conflict):
    # grouping: dict file->group id ; returns lists of (group, score-key) for pos and neg, one file per group
    keys=[k for k in G if row[k]['microscope']==M and row[k]['category']!='Autofocus']
    lab=collections.defaultdict(set)
    for k in G:   # conflicts judged over all files incl autofocus
        lab[grouping[k]].add(row[k]['positive'])
    pos,neg={}, {}
    for k in sorted(keys):
        g=grouping[k]
        if drop_conflict and lab[g]=={'0','1'}: continue
        (pos if row[k]['positive']=='1' else neg).setdefault(g,[]).append(k)
    return pos,neg
def k_lo(a,m): return int(np.floor(a*(m+1)))
def k_hi(b,m): return int(np.ceil((1-b)*(m+1)))
def three_way(sc,pos,neg,a,b,m=20,ndraw=1000,seed=1,dedup=False):
    rng=np.random.default_rng(seed); P=list(pos); N=list(neg); out=[]
    for _ in range(ndraw):
        cp=rng.choice(len(P),m,replace=False); cn=rng.choice(len(N),m,replace=False)
        s_cal_p=np.sort([sc[pos[P[i]][rng.integers(len(pos[P[i]]))]] for i in cp])
        s_cal_n=np.sort([sc[neg[N[i]][rng.integers(len(neg[N[i]]))]] for i in cn])
        kl=k_lo(a,m); tl=s_cal_p[kl-1] if kl>=1 else -np.inf
        kh=k_hi(b,m); th=s_cal_n[kh-1] if kh<=m else np.inf
        th=max(th,tl)
        sp=set(cp.tolist()); sn=set(cn.tolist())
        tp=np.array([sc[k] for i,g in enumerate(P) if i not in sp for k in (pos[g][:1] if dedup else pos[g])])
        tn=np.array([sc[k] for i,g in enumerate(N) if i not in sn for k in (neg[g][:1] if dedup else neg[g])])
        out.append([(tp<tl).mean(),(tn>=th).mean(),((tp>=tl)&(tp<th)).mean(),((tn>=tl)&(tn<th)).mean(),(tp>=th).mean(),(tn<tl).mean()])
    return np.array(out).mean(0)
SC=zscores()
oldgrp={k:("d",G[k]) for k in G}
for M in ("Microscope-1","Microscope-2"):
    pos,neg=build_sets(M,oldgrp,False)
    for a in (0.05,0.1):
        r=three_way(SC,pos,neg,a,a)
        print(M,a,"old-setting repro: miss %.3f fp %.3f refer_pos %.3f refer_neg %.3f"%tuple(r[:4]), "| neg fields",len(neg),"pos fields",len(pos))


# %% [cell 54]
SH={str(f):float(s) for f,s in zip(hs['files'],hs['sharp'])}
RW={r['folder']+"/"+r['file']:r for r in zs}
def qg(keys_read,keys_af):
    out=[]
    for fn in (lambda k:SH[k], lambda k:float(RW[k]['max_conf']), lambda k:float(RW[k]['n_det'])):
        out.append(round(auroc([fn(k) for k in keys_read],[fn(k) for k in keys_af]),3))
    return out
for M in ("Microscope-1","Microscope-2","Microscope-3"):
    af=[k for k in G if row[k]['microscope']==M and row[k]['category']=='Autofocus']
    rd_all=[k for k in G if row[k]['microscope']==M and row[k]['category']!='Autofocus']
    rd_pos=[k for k in rd_all if row[k]['positive']=='1']
    print(M,"readable=all",qg(rd_all,af),"readable=pos",qg(rd_pos,af))


# %% [cell 55]
mdgrp={k:("m",zmd[k]) for k in G}
TAGS={"baseline":"","stainaug":"_stainaug","y11s1280":"_y11s1280"}
MS=("Microscope-1","Microscope-2","Microscope-3")
clean={}
for M in MS:
    pos,neg=build_sets(M,mdgrp,True)
    clean[M]=(pos,neg)
    print(M,"clean pos images",len(pos),"clean neg images",len(neg),"| dup copies dropped pos",sum(len(v)-1 for v in pos.values()),"neg",sum(len(v)-1 for v in neg.values()))
def recal(sc,pos,a,m=20,ndraw=1000,seed=2):
    rng=np.random.default_rng(seed); P=list(pos); r=[]
    for _ in range(ndraw):
        c=rng.choice(len(P),m,replace=False); s=np.sort([sc[pos[P[i]][0]] for i in c])
        kl=k_lo(a,m); t=s[kl-1] if kl>=1 else -np.inf
        cs=set(c.tolist()); tp=np.array([sc[pos[g][0]] for i,g in enumerate(P) if i not in cs])
        r.append((tp<t).mean())
    r=np.array(r); return r.mean(),np.percentile(r,5),np.percentile(r,95)
R={}
for name,tag in TAGS.items():
    sc=zscores(tag); smen=men_scores(tag); d={}
    for M in MS:
        pos,neg=clean[M]; ps=np.array([sc[v[0]] for v in pos.values()]); ns=np.array([sc[v[0]] for v in neg.values()])
        d[f"{M}_npos"]=len(ps); d[f"{M}_nneg"]=len(ns)
        d[f"{M}_auroc"]=auroc(ps,ns) if len(ns)>=20 else None
        for a in (0.05,0.1):
            d[f"{M}_src_a{a}"]=float((ps<tau_lo(smen,a)).mean())
            d[f"{M}_tgt_a{a}"]=recal(sc,pos,a)
            if len(ns)>=40:
                tw=three_way(sc,pos,neg,a,a,dedup=True)
                d[f"{M}_sel_a{a}"]=dict(zip(["miss","fp","refer_pos","refer_neg","pos_auto","neg_auto"],tw.round(4).tolist()))
                # single threshold: sensitivity/specificity
                rng=np.random.default_rng(3); P=list(pos); ss=[];sp=[]
                for _ in range(1000):
                    c=rng.choice(len(P),20,replace=False); s=np.sort(ps[c]); t=s[k_lo(a,20)-1]
                    mask=np.ones(len(ps),bool); mask[c]=False
                    ss.append((ps[mask]>=t).mean()); sp.append((ns<t).mean())
                d[f"{M}_single_a{a}"]=(float(np.mean(ss)),float(np.mean(sp)))
    R[name]=d
import pprint
for name in R:
    print("=====",name)
    for k,v in R[name].items(): print(k, np.round(v,4) if isinstance(v,(float,tuple)) else v)


# %% [cell 56]
for name,tag in TAGS.items():
    sc=zscores(tag); M="Microscope-2"; pos,neg=clean[M]
    ps=np.array([sc[v[0]] for v in pos.values()]); ns=np.array([sc[v[0]] for v in neg.values()])
    for a in (0.05,0.1):
        tw=three_way(sc,pos,neg,a,a,dedup=True)
        R[name][f"{M}_sel_a{a}"]=dict(zip(["miss","fp","refer_pos","refer_neg","pos_auto","neg_auto"],tw.round(4).tolist()))
        rng=np.random.default_rng(3); ss=[];sp=[]
        for _ in range(1000):
            c=rng.choice(len(ps),20,replace=False); t=np.sort(ps[c])[k_lo(a,20)-1]
            mask=np.ones(len(ps),bool); mask[c]=False; ss.append((ps[mask]>=t).mean()); sp.append((ns<t).mean())
        R[name][f"{M}_single_a{a}"]=(float(np.mean(ss)),float(np.mean(sp)))
        print(name,a,R[name][f"{M}_sel_a{a}"],np.round(R[name][f"{M}_single_a{a}"],4))
# quality gate on clean readable set (deduped, conflicts dropped) vs autofocus
for M in MS:
    pos,neg=clean[M]; rd=[v[0] for v in pos.values()]+[v[0] for v in neg.values()]
    af=[k for k in G if row[k]['microscope']==M and row[k]['category']=='Autofocus']
    R["baseline"][f"{M}_qgate"]=qg(rd,af); print(M,"quality gate (sharp,max,ndet):",qg(rd,af),"n readable",len(rd),"n autofocus",len(af))
json.dump({k:{kk:(list(vv) if isinstance(vv,tuple) else vv) for kk,vv in v.items()} for k,v in R.items()},open(B+"/runs/clean_results.json","w"),indent=1,default=float)


# %% [cell 57]
import hashlib, csv, ast, numpy as np, os, collections
from sklearn.metrics import roc_auc_score
B2="/mnt/user-data/folders/paper4"; ZR=B2+"/dataset/ZNSMiDB (2)"
rows2=list(csv.DictReader(open(B2+"/runs/scores_znsm_images.csv")))
h1={}
for r in rows2:
    k=r['folder']+"/"+r['file']; h1[k]=hashlib.sha1(open(os.path.join(ZR,r['folder'],r['file']),'rb').read()).hexdigest()
labs=collections.defaultdict(set)
for r in rows2: labs[h1[r['folder']+"/"+r['file']]].add(r['positive'])
bad={h for h,s in labs.items() if len(s)==2}
def topk(r,k=10):
    l=sorted(ast.literal_eval(r['top50_conf']) if r['top50_conf'] else [],reverse=True)[:k]; return float(np.mean(l)) if l else 0.0
chk={}
for mic in ("Microscope-1","Microscope-2","Microscope-3"):
    P={};N={}
    for r in sorted(rows2,key=lambda r:(r['folder'],r['file'])):
        if r['microscope']!=mic or r['category']=='Autofocus': continue
        h=h1[r['folder']+"/"+r['file']]
        if h in bad: continue
        (P if r['positive']=='1' else N).setdefault(h,topk(r))
    p=np.array(list(P.values())); n=np.array(list(N.values()))
    chk[mic]=(p,n)
    au=roc_auc_score(np.r_[np.ones(len(p)),np.zeros(len(n))],np.r_[p,n]) if len(n)>5 else None
    print(mic,"npos",len(p),"nneg",len(n),"AUROC",None if au is None else round(au,4))
# source threshold, independent
bx=collections.defaultdict(list)
for r in csv.DictReader(open(B2+"/runs/scores_mendeley_boxes.csv")): bx[r['image_id']].append(float(r['conf']))
ids=[str(i) for i in np.load(B2+"/runs/crc_mendeley_curves.npz",allow_pickle=True)['ids']]
s=np.sort([np.mean(sorted(bx[i],reverse=True)[:10]) if bx.get(i) else 0.0 for i in ids])
for a in (0.05,0.1):
    t=np.partition(s,int(a*(len(s)+1))-1)[int(a*(len(s)+1))-1]
    print("src a",a,"tau",round(t,4),[round(float(np.mean(chk[m][0]<t)),4) for m in chk])
# recal expectation check, many draws
rg=np.random.default_rng(12345)
for m_ in chk:
    p=chk[m_][0]
    for a in (0.05,0.1):
        k=int(a*21); v=[]
        for _ in range(20000):
            idx=rg.permutation(len(p)); c,t_=p[idx[:20]],p[idx[20:]]
            v.append(np.mean(t_<np.sort(c)[k-1]))
        print(m_,a,"recal mean miss %.4f (theory k/(m+1)=%.4f, SE %.4f)"%(np.mean(v),k/21,np.std(v)/np.sqrt(len(v))))


# %% [cell 58]
def tw2(p,n,a,ndraw=10000,m=20,seed=777):
    rg=np.random.default_rng(seed); acc=np.zeros(4)
    kl=int(np.floor(a*(m+1))); kh=int(np.ceil((1-a)*(m+1)))
    for _ in range(ndraw):
        ip=rg.permutation(len(p)); inn=rg.permutation(len(n))
        cp,tp=p[ip[:m]],p[ip[m:]]; cn,tn=n[inn[:m]],n[inn[m:]]
        lo=np.sort(cp)[kl-1]; hi=max(np.sort(cn)[kh-1] if kh<=m else np.inf,lo)
        acc+= [np.mean(tp<lo),np.mean(tn>=hi),np.mean((tp>=lo)&(tp<hi)),np.mean((tn>=lo)&(tn<hi))]
    return acc/ndraw
for tag,nm in (("","baseline"),("_stainaug","stainaug"),("_y11s1280","y11s1280")):
    rr={r['folder']+"/"+r['file']:r for r in csv.DictReader(open(B2+f"/runs/scores_znsm_images{tag}.csv"))}
    for mic in ("Microscope-2","Microscope-3"):
        P={};N={}
        for k,r in sorted(rr.items()):
            if r['microscope']!=mic or r['category']=='Autofocus' or h1[k] in bad: continue
            (P if r['positive']=='1' else N).setdefault(h1[k],topk(r))
        p=np.array(list(P.values())); n=np.array(list(N.values()))
        for a in (0.05,0.1):
            print(nm,mic,a,"miss %.3f fp %.3f refer_pos %.3f refer_neg %.3f"%tuple(tw2(p,n,a)))


# %% [cell 59]
def clean_sets(tag):
    rr={r['folder']+"/"+r['file']:r for r in csv.DictReader(open(B2+f"/runs/scores_znsm_images{tag}.csv"))}
    out={}
    for mic in ("Microscope-1","Microscope-2","Microscope-3"):
        P={};N={}
        for k,r in sorted(rr.items()):
            if r['microscope']!=mic or r['category']=='Autofocus' or h1[k] in bad: continue
            (P if r['positive']=='1' else N).setdefault(h1[k],topk(r))
        out[mic]=(np.array(list(P.values())),np.array(list(N.values())))
    return out
cs=clean_sets("")
rg=np.random.default_rng(2); f1=[]
for mic,(p,n) in cs.items():
    for a in (0.05,0.1):
        k=int(np.floor(a*21)); v=[]
        for _ in range(10000):
            idx=rg.permutation(len(p)); v.append(np.mean(p[idx[20:]]<np.sort(p[idx[:20]])[k-1]))
        v=np.array(v); src=float(np.mean(p<tau_lo(sm,a)))
        f1.append(dict(alpha=a,microscope=mic,n_pos=len(p),source_miss=round(src,4),target_mean=round(v.mean(),4),target_p5=round(np.percentile(v,5),4),target_p95=round(np.percentile(v,95),4)))
with open(B+"/figures/fig1_data.csv","w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=list(f1[0])); w.writeheader(); w.writerows(f1)
for x in f1: print(x)
FIN={}
for tag,nm in (("","baseline"),("_stainaug","stainaug"),("_y11s1280","y11s1280")):
    c=clean_sets(tag)
    for mic in ("Microscope-2","Microscope-3"):
        p,n=c[mic]
        for a in (0.05,0.1):
            r=tw2(p,n,a); FIN[(nm,mic,a)]=dict(miss=r[0],fp=r[1],refer_pos=r[2],refer_neg=r[3],pos_auto=1-r[0]-r[2],neg_auto=1-r[1]-r[3])
with open(B+"/figures/fig2_data.csv","w",newline="") as fh:
    w=csv.writer(fh); w.writerow(["model","microscope","alpha","miss","fp","refer_pos","refer_neg","pos_auto","neg_auto"])
    for (nm,mic,a),d in FIN.items(): w.writerow([nm,mic,a]+[round(d[x],4) for x in ("miss","fp","refer_pos","refer_neg","pos_auto","neg_auto")])
for kk,d in FIN.items(): print(kk,{x:round(v,3) for x,v in d.items()})


# %% [cell 60]
apply_figure_style(sizes=(9, 8, 7))
f1r=list(csv.DictReader(open(B+"/figures/fig1_data.csv")))
# Shows: Fig 2 (transfer): dot plot, microscopes 1-3 across, share of positive images missed up; source-calibrated vs 20-image target-calibrated threshold. Source misses 0.35-0.51 at alpha 0.05 and 0.52-0.60 at 0.10; target 0.047-0.048 and 0.095-0.096.
# Changed: recomputed on the conflict-free, deduplicated ZNSM-iDB set (byte-identical copies counted once, cross-label copies removed); 10,000 draws.
# Methods: fig1_transfer.png
# 1. Image score: mean of the ten highest detection confidences of the baseline YOLO11n; autofocus frames excluded.
# 2. ZNSM-iDB files grouped by byte identity; groups holding both positive and negative labels removed; one file per group.
# 3. Source threshold: class-conditional conformal lower threshold on 249 positive Mendeley validation/test images.
# 4. Target threshold: same rule on 20 random positive target images; miss evaluated on the remaining positives; mean and 5th-95th percentile over 10,000 draws.
fig,axes=plt.subplots(1,2,figsize=(7.0,2.7),sharey=True); fig.subplots_adjust(wspace=0.08)
for ax,a,L in zip(axes,("0.05","0.1"),"ab"):
    rr=[r for r in f1r if r['alpha']==a]; x=np.arange(3)
    ax.plot(x-0.12,[float(r['source_miss']) for r in rr],"o",mfc="white",mec="#B2182B",mew=1.6,ms=7,ls="none",label="Threshold calibrated on source (Mendeley)")
    m_=np.array([float(r['target_mean']) for r in rr]); lo=m_-np.array([float(r['target_p5']) for r in rr]); hi=np.array([float(r['target_p95']) for r in rr])-m_
    ax.errorbar(x+0.12,m_,yerr=[lo,hi],fmt="s",color="#2166AC",ms=6,capsize=3,lw=1.3,label="Threshold calibrated on 20 target images (5th–95th pct.)")
    ax.axhline(float(a),ls="--",color="#6B6B6B",lw=1); ax.text(2.45,float(a)+0.012,f"target α = {float(a):.2f}",ha="right",fontsize=7,color="#6B6B6B")
    ax.set_xticks(x); ax.set_xticklabels(["Microscope 1","Microscope 2","Microscope 3"]); ax.set_xlim(-0.5,2.5); ax.set_ylim(0,0.66)
    ax.set_title(f"Target miss rate α = {float(a):.2f}",loc="left"); panel_letter(ax,L,dx=-0.2 if L=="a" else -0.06)
axes[0].set_ylabel("Positive images missed"); goodness_arrow(axes[0],"lower = better")
h,l=axes[0].get_legend_handles_labels(); fig.legend(h,l,loc="lower center",ncol=2,frameon=False,fontsize=8,bbox_to_anchor=(0.5,-0.1))
fig.savefig(B+"/figures/fig1_transfer.png"); check_figure(fig,B+"/figures/fig1_transfer.png",final_width_in=7.2,min_pt=7); plt.close(fig)

f2r=[r for r in csv.DictReader(open(B+"/figures/fig2_data.csv")) if r['model']=='baseline']
# Shows: Fig 3 (three-way rule): stacked bars, share of images, positives and negatives of microscopes 2 and 3, alpha=beta 0.05 and 0.10. Errors 4.7-9.6%; negatives referred 57-92% (0.05) and 30-76% (0.10).
# Changed: recomputed on the conflict-free set; Microscope 1 replaced by Microscope 3 (Microscope 1 keeps one clean negative); 10,000 draws.
# Methods: fig2_threeway.png
# 1. Baseline YOLO11n image score (mean of top-10 confidences); autofocus frames excluded; conflict-free, deduplicated ZNSM-iDB set.
# 2. Lower threshold from 20 positive and upper threshold from 20 negative target images, class-conditional conformal.
# 3. Below lower = negative, at or above upper = positive, otherwise referred to a microscopist.
# 4. Bars: mean share over 10,000 draws, evaluated on images not used for calibration.
fig,axes=plt.subplots(1,2,figsize=(7.0,2.7),sharey=True); fig.subplots_adjust(wspace=0.14)
labels=["Microscope 2\npositive images","Microscope 2\nnegative images","Microscope 3\npositive images","Microscope 3\nnegative images"]
C_OK,C_REF,C_ERR="#2166AC","#BDBDBD","#D6604D"
for ax,a,L in zip(axes,("0.05","0.1"),"ab"):
    rr={r['microscope']:r for r in f2r if r['alpha']==a}; segs=[]
    for mic in ("Microscope-2","Microscope-3"):
        r=rr[mic]; segs+=[(float(r['pos_auto']),float(r['refer_pos']),float(r['miss'])),(float(r['neg_auto']),float(r['refer_neg']),float(r['fp']))]
    y=np.arange(4)[::-1]
    for yi,(ok,ref,err) in zip(y,segs):
        ax.barh(yi,ok,color=C_OK,height=0.62); ax.barh(yi,ref,left=ok,color=C_REF,height=0.62)
        ax.barh(yi,err,left=ok+ref,color=C_ERR,height=0.62,hatch="////",edgecolor="white",lw=0)
        if ok>=0.08: ax.text(ok/2,yi,f"{ok*100:.0f}%",ha="center",va="center",color="white",fontsize=7)
        if ref>=0.08: ax.text(ok+ref/2,yi,f"{ref*100:.0f}%",ha="center",va="center",color="black",fontsize=7)
    ax.set_yticks(y); ax.set_yticklabels(labels); ax.set_xlim(0,1); ax.set_xticks([0,.25,.5,.75,1]); ax.set_xticklabels(["0","25","50","75","100"])
    ax.set_xlabel("Share of images (%)"); ax.set_title(f"α = β = {float(a):.2f}",loc="left"); panel_letter(ax,L,dx=-0.42 if L=="a" else -0.05)
fig.legend(handles=[Patch(color=C_OK,label="Decided automatically, correct"),Patch(color=C_REF,label="Referred to microscopist"),Patch(facecolor=C_ERR,hatch="////",edgecolor="white",label="Decided automatically, wrong")],loc="lower center",ncol=3,frameon=False,fontsize=8,bbox_to_anchor=(0.55,-0.14))
fig.savefig(B+"/figures/fig2_threeway.png"); check_figure(fig,B+"/figures/fig2_threeway.png",final_width_in=7.2,min_pt=7); plt.close(fig)


# %% [cell 61]
# Shows: Fig 2 (transfer): dot plot, microscopes 1-3 across, share of positive images missed up; source-calibrated vs 20-image target-calibrated threshold. Source misses 0.35-0.51 at alpha 0.05 and 0.52-0.60 at 0.10; target 0.047-0.048 and 0.095-0.096.
# Changed: target-alpha label moved between microscopes 1 and 2 so it no longer touches the error bars.
# Methods: fig1_transfer.png
# 1. Image score: mean of the ten highest detection confidences of the baseline YOLO11n; autofocus frames excluded.
# 2. ZNSM-iDB files grouped by byte identity; groups holding both positive and negative labels removed; one file per group.
# 3. Source threshold: class-conditional conformal lower threshold on 249 positive Mendeley validation/test images.
# 4. Target threshold: same rule on 20 random positive target images; miss evaluated on the remaining positives; mean and 5th-95th percentile over 10,000 draws.
fig,axes=plt.subplots(1,2,figsize=(7.0,2.7),sharey=True); fig.subplots_adjust(wspace=0.08)
for ax,a,L in zip(axes,("0.05","0.1"),"ab"):
    rr=[r for r in f1r if r['alpha']==a]; x=np.arange(3)
    ax.plot(x-0.12,[float(r['source_miss']) for r in rr],"o",mfc="white",mec="#B2182B",mew=1.6,ms=7,ls="none",label="Threshold calibrated on source (Mendeley)")
    m_=np.array([float(r['target_mean']) for r in rr]); lo=m_-np.array([float(r['target_p5']) for r in rr]); hi=np.array([float(r['target_p95']) for r in rr])-m_
    ax.errorbar(x+0.12,m_,yerr=[lo,hi],fmt="s",color="#2166AC",ms=6,capsize=3,lw=1.3,label="Threshold calibrated on 20 target images (5th–95th pct.)")
    ax.axhline(float(a),ls="--",color="#6B6B6B",lw=1); ax.text(0.62,float(a)+0.012,f"target α = {float(a):.2f}",ha="center",fontsize=7,color="#6B6B6B")
    ax.set_xticks(x); ax.set_xticklabels(["Microscope 1","Microscope 2","Microscope 3"]); ax.set_xlim(-0.5,2.5); ax.set_ylim(0,0.66)
    ax.set_title(f"Target miss rate α = {float(a):.2f}",loc="left"); panel_letter(ax,L,dx=-0.2 if L=="a" else -0.06)
axes[0].set_ylabel("Positive images missed"); goodness_arrow(axes[0],"lower = better")
h,l=axes[0].get_legend_handles_labels(); fig.legend(h,l,loc="lower center",ncol=2,frameon=False,fontsize=8,bbox_to_anchor=(0.5,-0.1))
fig.savefig(B+"/figures/fig1_transfer.png"); check_figure(fig,B+"/figures/fig1_transfer.png",final_width_in=7.2,min_pt=7); plt.close(fig)


# %% [cell 62]
def zpath_clean(cat,m):
    ks=sorted(k for k in G if row[k]['category']==cat and row[k]['microscope']==f"Microscope-{m}" and ("Autofocus" in cat or h1[k] not in bad))
    if cat=='Autofocus': ks=[k for k in ks if k.startswith(f"Autofocus_Microscope-{m}_set1/")]
    return B+"/dataset/ZNSMiDB (2)/"+ks[0]
print([os.path.relpath(zpath_clean(c,m),B) for c,_ in cats for m in (1,2,3)])
# Shows: Fig 1 (data): image grid. Row a: Mendeley source fields with annotated bacilli boxes, incl. one field duplicated across splits and camera labels (14 vs 7 boxes). Grid b: ZNSM-iDB microscopes 1-3 by category.
# Changed: negative examples now taken from files with no byte-identical copy in a positive folder.
# Methods: fig0_data_examples.png
# 1. Mendeley: first unique JPEG field (by image id) with 5-15 boxes on yellowish and on purplish/pinkish background; one near-duplicate pair from the audit.
# 2. Ground-truth boxes drawn from the cleaned YOLO labels.
# 3. ZNSM-iDB: first file (by name) of each category and microscope among files without a conflicting copy; autofocus from set 1; image-level labels only.
# 4. Each field centre-cropped to 4:3 and shown without other processing.
fig=plt.figure(figsize=(7.2,6.7))
gs=fig.add_gridspec(5,4,height_ratios=[1,0.16,1,1,1],left=0.075,right=0.995,top=0.925,bottom=0.005,wspace=0.04,hspace=0.12)
for j,r in enumerate(mrows):
    ax=fig.add_subplot(gs[0,j]); im,crop,s=load(DC+r['path']); ax.imshow(im); ax.set_axis_off()
    W,H=int(r['width']),int(r['height'])
    for cx,cy,bw,bh in boxes(r):
        ax.add_patch(Rectangle((((cx-bw/2)*W-crop[0])*s,((cy-bh/2)*H-crop[1])*s),bw*W*s,bh*H*s,fill=False,ec="#00E5FF",lw=0.9))
    sub=f"{r['split']} · {r['device']} · {r['n_bacilli']} boxes" if j>=2 else f"{r['n_bacilli']} boxes"
    ax.set_title(mtitles[j]+"\n"+sub,fontsize=7,loc="left",pad=2)
    if j==0: panel_letter(ax,"a",dx=-0.2,dy=1.2)
for j,(cat,lab) in enumerate(cats):
    for i,m in enumerate((1,2,3)):
        ax=fig.add_subplot(gs[2+i,j]); im,_,_=load(zpath_clean(cat,m)); ax.imshow(im)
        ax.set_xticks([]); ax.set_yticks([]); set_frame(ax,"none")
        if i==0: ax.set_title(lab,fontsize=8,loc="left",pad=2)
        if j==0:
            ax.set_ylabel(f"Microscope {m}",fontsize=8)
            if i==0: panel_letter(ax,"b",dx=-0.2,dy=1.12)
fig.text(0.075,0.998,"Source: Mendeley ZN dataset (boxes: annotated bacilli)",fontsize=9,va="top")
fig.text(0.075,0.722,"Target: ZNSM-iDB, three microscopes (image-level labels)",fontsize=9,va="top")
fig.savefig(B+"/figures/fig0_data_examples.png"); check_figure(fig,B+"/figures/fig0_data_examples.png",final_width_in=7.2,min_pt=7); plt.close(fig)


# %% [cell 63]
allk=[r['folder']+"/"+r['file'] for r in rows2]; R2={r['folder']+"/"+r['file']:r for r in rows2}
g=collections.defaultdict(list)
for k in allk: g[h1[k]].append(k)
print("files",len(allk),"distinct contents",len(g),"groups with copies",sum(len(v)>1 for v in g.values()),"redundant copies",sum(len(v)-1 for v in g.values()))
print("groups spanning microscopes",sum(len({R2[k]['microscope'] for k in v})>1 for v in g.values()))
print("conflicting groups",len(bad), "files in them",sum(len(g[h]) for h in bad))
cat_pairs=collections.Counter()
for v in g.values():
    if len(v)>1: cat_pairs[(R2[v[0]]['microscope'],tuple(sorted({R2[k]['category'] for k in v})))]+=len(v)-1
for k,v in sorted(cat_pairs.items()): print(k,v)
for mic in ("Microscope-1","Microscope-2","Microscope-3"):
    fl=[k for k in allk if R2[k]['microscope']==mic and R2[k]['category']!='Autofocus' and R2[k]['positive']=='1']
    print(mic,"positive files",len(fl),"distinct",len({h1[k] for k in fl}),"distinct non-conflict",len({h1[k] for k in fl if h1[k] not in bad}))


# %% [cell 64]
with open(B+"/runs/znsm_removed_and_duplicates.csv","w",newline="") as fh:
    w=csv.writer(fh); w.writerow(["file","microscope","category","label","content_group","status"])
    for h,v in sorted(g.items()):
        for i,k in enumerate(sorted(v)):
            r=R2[k]; st="removed_conflicting_labels" if h in bad else ("kept" if i==0 else "duplicate_copy_not_counted")
            w.writerow([k,r['microscope'],r['category'],"positive" if r['positive']=='1' else "negative",h[:12],st])
print(collections.Counter(x for x in (("removed_conflicting_labels" if h in bad else None) for h,v in g.items() for _ in v) if x))


# %% [cell 65]
TAG="_y11s1280"
csY=clean_sets(TAG); smY=men_scores(TAG)
rg=np.random.default_rng(2); f1=[]
for mic,(p,n) in csY.items():
    for a in (0.05,0.1):
        k=int(np.floor(a*21)); v=[]
        for _ in range(10000):
            idx=rg.permutation(len(p)); v.append(np.mean(p[idx[20:]]<np.sort(p[idx[:20]])[k-1]))
        v=np.array(v)
        f1.append(dict(alpha=a,microscope=mic,n_pos=len(p),source_miss=round(float(np.mean(p<tau_lo(smY,a))),4),target_mean=round(v.mean(),4),target_p5=round(np.percentile(v,5),4),target_p95=round(np.percentile(v,95),4)))
with open(B+"/figures/fig1_data.csv","w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=list(f1[0])); w.writeheader(); w.writerows(f1)
for x in f1: print(x)
# independent check of source miss for y11s: separate parsing, np.partition threshold
bxY=collections.defaultdict(list)
for r in csv.DictReader(open(B2+"/runs/scores_mendeley_boxes_y11s1280.csv")): bxY[r['image_id']].append(float(r['conf']))
sY=np.sort([np.mean(sorted(bxY[i],reverse=True)[:10]) if bxY.get(i) else 0.0 for i in ids])
for a in (0.05,0.1):
    kk=int(a*(len(sY)+1)); t=np.partition(sY,kk-1)[kk-1]
    print("check src",a,round(t,4),[round(float(np.mean(csY[m][0]<t)),4) for m in csY])
# quality gate with y11s detections
RWY={r['folder']+"/"+r['file']:r for r in csv.DictReader(open(B2+f"/runs/scores_znsm_images{TAG}.csv"))}
for M in MS:
    pos,neg=clean[M]; rd=[v[0] for v in pos.values()]+[v[0] for v in neg.values()]
    af=[k for k in G if row[k]['microscope']==M and row[k]['category']=='Autofocus']
    print(M,"qgate y11s (sharp,max,ndet):",[round(auroc([fn(k) for k in rd],[fn(k) for k in af]),3) for fn in (lambda k:SH[k],lambda k:float(RWY[k]['max_conf']),lambda k:float(RWY[k]['n_det']))])
print(R["y11s1280"]["Microscope-2_single_a0.05"],R["y11s1280"]["Microscope-2_single_a0.1"],R["y11s1280"]["Microscope-3_single_a0.05"],R["y11s1280"]["Microscope-3_single_a0.1"])


# %% [cell 66]
apply_figure_style(sizes=(9, 8, 7))
f1r=list(csv.DictReader(open(B+"/figures/fig1_data.csv")))
# Shows: Fig 2 (transfer): dot plot, microscopes 1-3 across, share of positive images missed up; source-calibrated vs 20-image target-calibrated threshold, YOLO11s. Source misses 0.18-0.36 at alpha 0.05 and 0.25-0.46 at 0.10; target 0.046-0.047 and 0.095-0.096.
# Changed: main detector is now YOLO11s at 1,280 px instead of YOLO11n.
# Methods: fig1_transfer.png
# 1. Image score: mean of the ten highest detection confidences of YOLO11s (1,280 px); autofocus frames excluded.
# 2. ZNSM-iDB files grouped by byte identity; groups holding both positive and negative labels removed; one file per group.
# 3. Source threshold: class-conditional conformal lower threshold on 249 positive Mendeley validation/test images.
# 4. Target threshold: same rule on 20 random positive target images; miss evaluated on the remaining positives; mean and 5th-95th percentile over 10,000 draws.
fig,axes=plt.subplots(1,2,figsize=(7.0,2.7),sharey=True); fig.subplots_adjust(wspace=0.08)
for ax,a,L in zip(axes,("0.05","0.1"),"ab"):
    rr=[r for r in f1r if r['alpha']==a]; x=np.arange(3)
    ax.plot(x-0.12,[float(r['source_miss']) for r in rr],"o",mfc="white",mec="#B2182B",mew=1.6,ms=7,ls="none",label="Threshold calibrated on source (Mendeley)")
    m_=np.array([float(r['target_mean']) for r in rr]); lo=m_-np.array([float(r['target_p5']) for r in rr]); hi=np.array([float(r['target_p95']) for r in rr])-m_
    ax.errorbar(x+0.12,m_,yerr=[lo,hi],fmt="s",color="#2166AC",ms=6,capsize=3,lw=1.3,label="Threshold calibrated on 20 target images (5th–95th pct.)")
    ax.axhline(float(a),ls="--",color="#6B6B6B",lw=1); ax.text(0.62,float(a)+0.012,f"target α = {float(a):.2f}",ha="center",fontsize=7,color="#6B6B6B")
    ax.set_xticks(x); ax.set_xticklabels(["Microscope 1","Microscope 2","Microscope 3"]); ax.set_xlim(-0.5,2.5); ax.set_ylim(0,0.52)
    ax.set_title(f"Target miss rate α = {float(a):.2f}",loc="left"); panel_letter(ax,L,dx=-0.2 if L=="a" else -0.06)
axes[0].set_ylabel("Positive images missed"); goodness_arrow(axes[0],"lower = better")
h,l=axes[0].get_legend_handles_labels(); fig.legend(h,l,loc="lower center",ncol=2,frameon=False,fontsize=8,bbox_to_anchor=(0.5,-0.1))
fig.savefig(B+"/figures/fig1_transfer.png"); check_figure(fig,B+"/figures/fig1_transfer.png",final_width_in=7.2,min_pt=7); plt.close(fig)

f2r=[r for r in csv.DictReader(open(B+"/figures/fig2_data.csv")) if r['model']=='y11s1280']
# Shows: Fig 3 (three-way rule): stacked bars, share of images, positives and negatives of microscopes 2 and 3, YOLO11s, alpha=beta 0.05 and 0.10. Errors 4.6-9.6%; negatives referred 48-61% (0.05) and 18-28% (0.10).
# Changed: main detector is now YOLO11s at 1,280 px instead of YOLO11n.
# Methods: fig2_threeway.png
# 1. YOLO11s (1,280 px) image score (mean of top-10 confidences); autofocus frames excluded; conflict-free, deduplicated ZNSM-iDB set.
# 2. Lower threshold from 20 positive and upper threshold from 20 negative target images, class-conditional conformal.
# 3. Below lower = negative, at or above upper = positive, otherwise referred to a microscopist.
# 4. Bars: mean share over 10,000 draws, evaluated on images not used for calibration.
fig,axes=plt.subplots(1,2,figsize=(7.0,2.7),sharey=True); fig.subplots_adjust(wspace=0.14)
for ax,a,L in zip(axes,("0.05","0.1"),"ab"):
    rr={r['microscope']:r for r in f2r if r['alpha']==a}; segs=[]
    for mic in ("Microscope-2","Microscope-3"):
        r=rr[mic]; segs+=[(float(r['pos_auto']),float(r['refer_pos']),float(r['miss'])),(float(r['neg_auto']),float(r['refer_neg']),float(r['fp']))]
    y=np.arange(4)[::-1]
    for yi,(ok,ref,err) in zip(y,segs):
        ax.barh(yi,ok,color=C_OK,height=0.62); ax.barh(yi,ref,left=ok,color=C_REF,height=0.62)
        ax.barh(yi,err,left=ok+ref,color=C_ERR,height=0.62,hatch="////",edgecolor="white",lw=0)
        if ok>=0.08: ax.text(ok/2,yi,f"{ok*100:.0f}%",ha="center",va="center",color="white",fontsize=7)
        if ref>=0.08: ax.text(ok+ref/2,yi,f"{ref*100:.0f}%",ha="center",va="center",color="black",fontsize=7)
    ax.set_yticks(y); ax.set_yticklabels(labels); ax.set_xlim(0,1); ax.set_xticks([0,.25,.5,.75,1]); ax.set_xticklabels(["0","25","50","75","100"])
    ax.set_xlabel("Share of images (%)"); ax.set_title(f"α = β = {float(a):.2f}",loc="left"); panel_letter(ax,L,dx=-0.42 if L=="a" else -0.05)
fig.legend(handles=[Patch(color=C_OK,label="Decided automatically, correct"),Patch(color=C_REF,label="Referred to microscopist"),Patch(facecolor=C_ERR,hatch="////",edgecolor="white",label="Decided automatically, wrong")],loc="lower center",ncol=3,frameon=False,fontsize=8,bbox_to_anchor=(0.55,-0.14))
fig.savefig(B+"/figures/fig2_threeway.png"); check_figure(fig,B+"/figures/fig2_threeway.png",final_width_in=7.2,min_pt=7); plt.close(fig)
for r in f2r: print(r)


# %% [cell 67]
rng=np.random.default_rng(7)
# (a) Mendeley duplicate groups: pixel MAD within groups vs unrelated pairs
def smallM(p): return np.asarray(Image.open(DC+p).convert('L').resize((160,120)),float)
mg=collections.defaultdict(list)
for r in men:
    if not r['dup_group'].startswith('u'): mg[r['dup_group']].append(r)
within=[]
for v in mg.values():
    a=smallM(v[0]['path'])
    for r in v[1:]: within.append(np.abs(a-smallM(r['path'])).mean())
uni=[r for r in men if r['path'].endswith('.jpg')]; unrel=[]
while len(unrel)<300:
    a,b=rng.choice(len(uni),2,replace=False)
    if uni[a]['dup_group']!=uni[b]['dup_group']: unrel.append(np.abs(smallM(uni[a]['path'])-smallM(uni[b]['path'])).mean())
within=np.array(within); unrel=np.array(unrel)
print("Mendeley within-group pairs",len(within),"MAD pct 50/90/max",np.percentile(within,[50,90,100]).round(2),"| unrelated pct 1/5/50",np.percentile(unrel,[1,5,50]).round(2),"| within > unrelated 1st pct:",int((within>np.percentile(unrel,1)).sum()))
# (c) bootstrap CI AUROC, y11s, top10 and max
RWY={r['folder']+"/"+r['file']:r for r in csv.DictReader(open(B2+"/runs/scores_znsm_images_y11s1280.csv"))}
for mic in ("Microscope-2","Microscope-3"):
    P={};N={};PM={};NM={}
    for k,r in sorted(RWY.items()):
        if r['microscope']!=mic or r['category']=='Autofocus' or h1[k] in bad: continue
        d,dm=(P,PM) if r['positive']=='1' else (N,NM)
        d.setdefault(h1[k],topk(r)); dm.setdefault(h1[k],float(r['max_conf']))
    p=np.array(list(P.values())); n=np.array(list(N.values()))
    bs=[auroc(p[rng.integers(len(p),size=len(p))],n[rng.integers(len(n),size=len(n))]) for _ in range(2000)]
    print(mic,"AUROC top10 %.3f CI %.3f-%.3f"%(auroc(p,n),*np.percentile(bs,[2.5,97.5])),"| max-score AUROC %.3f"%auroc(np.array(list(PM.values())),np.array(list(NM.values()))))
    # (b) per-draw spread and exceedance, three-way y11s
    for a in (0.05,0.1):
        kl=int(np.floor(a*21)); kh=int(np.ceil((1-a)*21)); M_=[];F_=[];RN=[]
        rg2=np.random.default_rng(11)
        for _ in range(10000):
            ip=rg2.permutation(len(p)); inn=rg2.permutation(len(n))
            lo=np.sort(p[ip[:20]])[kl-1]; hi=max(np.sort(n[inn[:20]])[kh-1],lo)
            tp=p[ip[20:]]; tn=n[inn[20:]]
            M_.append(np.mean(tp<lo)); F_.append(np.mean(tn>=hi)); RN.append(np.mean((tn>=lo)&(tn<hi)))
        M_,F_,RN=map(np.array,(M_,F_,RN))
        print("  a",a,"miss mean %.3f p95 %.3f P(miss>a) %.2f | fp mean %.3f p95 %.3f P(fp>a) %.2f | refer_neg p5-p95 %.2f-%.2f"%(M_.mean(),np.percentile(M_,95),(M_>a).mean(),F_.mean(),np.percentile(F_,95),(F_>a).mean(),*np.percentile(RN,[5,95])))
# (d) set structure
for mic in ("Microscope-1","Microscope-2","Microscope-3"):
    ps=collections.Counter(); ns=collections.Counter()
    for k,r in RWY.items():
        if r['microscope']!=mic or r['category']=='Autofocus' or h1[k] in bad: continue
        (ps if r['positive']=='1' else ns)[r['folder']]+=1
    print(mic,"positive folders",len(ps),"negative folders",dict(ns))
# (e) CRC infeasible handling check on baseline curves
FNR=crc['FNR']; lams=crc['lams']; n_=len(FNR); res=[]
rg3=np.random.default_rng(0)
for _ in range(2000):
    idx=rg3.permutation(n_); c,t=idx[:n_//2],idx[n_//2:]; m=len(c)
    Rh=FNR[c].mean(0); ok=(m/(m+1))*Rh+1/(m+1)<=0.10
    j=np.where(ok)[0].max() if ok.any() else 0
    res.append((ok.any(),FNR[t][:,j].mean()))
res=np.array(res,float); print("CRC a=0.1 recheck (infeasible->lambda=0): feasible %.3f mean loss %.4f; lams[0]=%.3f"%(res[:,0].mean(),res[:,1].mean(),lams[0]))


# %% [cell 68]
print("stored npz FNR at lambda=0 mean:",FNR[:,0].mean())
hdr=open(B+"/runs/scores_mendeley_boxes_y11s1280.csv").readline(); print(hdr.strip())
YM=B+"/data_clean/yolo_mendeley"
def gt(iid):
    for sp in ("val","test"):
        p=f"{YM}/labels/{sp}/{iid}.txt"
        if os.path.exists(p): return [list(map(float,l.split()[1:5])) for l in open(p) if l.strip()]
    return None
def iou(a,b):
    ax0,ay0,ax1,ay1=a[0]-a[2]/2,a[1]-a[3]/2,a[0]+a[2]/2,a[1]+a[3]/2
    bx0,by0,bx1,by1=b[0]-b[2]/2,b[1]-b[3]/2,b[0]+b[2]/2,b[1]+b[3]/2
    iw=max(0,min(ax1,bx1)-max(ax0,bx0)); ih=max(0,min(ay1,by1)-max(ay0,by0)); I=iw*ih
    return I/(a[2]*a[3]+b[2]*b[3]-I+1e-12)
lam=np.round(np.arange(0,0.6001,0.001),3)
def crc_check(tag):
    det=collections.defaultdict(list)
    for r in csv.DictReader(open(B+f"/runs/scores_mendeley_boxes{tag}.csv")):
        if r['split'] in('val','test'): det[r['image_id']].append((float(r['cx']),float(r['cy']),float(r['w']),float(r['h']),float(r['conf'])))
    L=[]; 
    for i in ids249:
        g=gt(i); cov=[]
        for gb in g:
            c=[d[4] for d in det.get(i,[]) if iou(gb,d[:4])>=0.5]; cov.append(max(c) if c else -1.0)
        cov=np.array(cov); L.append([(cov<l).mean() for l in lam])
    L=np.array(L); out={"floor":L[:,0].mean()}
    rg=np.random.default_rng(0)
    for a in (0.1,0.2):
        fe=[];ls=[]
        for _ in range(2000):
            idx=rg.permutation(len(L)); c,t=idx[:len(L)//2],idx[len(L)//2:]; m=len(c)
            ok=(m/(m+1))*L[c].mean(0)+1/(m+1)<=a
            j=np.where(ok)[0].max() if ok.any() else 0
            fe.append(ok.any()); ls.append(L[t][:,j].mean())
        out[a]=(np.mean(fe),np.mean(ls))
    return out
for tag,nm in (("_y11s1280","y11s"),("","y11n"),("_stainaug","stainaug")):
    o=crc_check(tag); print(nm,"floor %.4f | a0.1 feasible %.3f miss %.4f | a0.2 feasible %.3f miss %.4f"%(o['floor'],*o[0.1],*o[0.2]))


# %% [cell 69]
thr=np.percentile(unrel,1); sus=[]
for g_,v in mg.items():
    a=smallM(v[0]['path'])
    for r in v[1:]:
        d=np.abs(a-smallM(r['path'])).mean()
        if d>thr: sus.append((v[0],r,round(d,1)))
print(len(sus),[(x[0]['image_id'],x[1]['image_id'],x[2],x[0]['n_bacilli'],x[1]['n_bacilli']) for x in sus])
fig,ax=plt.subplots(len(sus),2,figsize=(5,1.9*len(sus)))
for i,(r0,r1,d) in enumerate(sus):
    for j,r in enumerate((r0,r1)):
        ax[i,j].imshow(Image.open(DC+r['path']).convert('RGB').resize((400,300))); ax[i,j].set_axis_off(); ax[i,j].set_title(f"{r['image_id']} n={r['n_bacilli']} MAD {d}",fontsize=6)
fig.savefig(os.environ.get("CS_WORKDIR",".")+"/.cache/mend_sus.png",dpi=110); plt.close(fig)


# %% [cell 70]
def ap50_from_csv(tag, split="test"):
    det=collections.defaultdict(list)
    for r in csv.DictReader(open(B+f"/runs/scores_mendeley_boxes{tag}.csv")):
        if r['split']==split: det[r['image_id']].append((float(r['cx']),float(r['cy']),float(r['w']),float(r['h']),float(r['conf'])))
    lbl=sorted(glob.glob(f"{YM}/labels/{split}/*.txt")); imgs=[os.path.basename(p)[:-4] for p in lbl]
    allp=[];npos=0
    for iid in imgs:
        g=[list(map(float,l.split()[1:5])) for l in open(f"{YM}/labels/{split}/{iid}.txt") if l.strip()]; npos+=len(g)
        used=[False]*len(g)
        for d in sorted(det.get(iid,[]),key=lambda d:-d[4]):
            best,bi=0.0,-1
            for j,gb in enumerate(g):
                if not used[j]:
                    v=iou(gb,d[:4])
                    if v>best: best,bi=v,j
            if best>=0.5: used[bi]=True; allp.append((d[4],1))
            else: allp.append((d[4],0))
    allp.sort(key=lambda x:-x[0]); tp=np.cumsum([x[1] for x in allp]); fp=np.cumsum([1-x[1] for x in allp])
    rec=tp/npos; prec=tp/np.maximum(tp+fp,1e-9)
    # COCO-style 101-point interpolated AP
    mpre=np.concatenate([[1],prec,[0]]); mrec=np.concatenate([[0],rec,[1]])
    mpre=np.flip(np.maximum.accumulate(np.flip(mpre)))
    x=np.linspace(0,1,101); ap=np.trapz(np.interp(x,mrec,mpre),x)
    n_img_det=sum(1 for i in imgs if det.get(i))
    return round(ap,3), round(rec[-1],3), len(imgs), n_img_det, sum(len(v) for k,v in det.items())
for tag,nm in (("","y11n"),("_stainaug","stainaug"),("_y11s1280","y11s")):
    print(nm, "AP50, max recall, n test imgs, imgs with dets, n dets:", ap50_from_csv(tag))
print(len(glob.glob(f"{YM}/images/test/*")), "test images on disk")


# %% [cell 71]
import os, csv, json, ast, hashlib, collections, numpy as np
B="/mnt/user-data/folders/paper4"; ZR=B+"/dataset/ZNSMiDB (2)"; YM=B+"/data_clean/yolo_mendeley"
CACHE=os.environ.get("CS_WORKDIR",".")+"/.cache"; os.makedirs(CACHE,exist_ok=True)
print("kernel has h1:", 'h1' in globals())
hp=CACHE+"/znsm_md5.json"
if os.path.exists(hp): H=json.load(open(hp))
else:
    H={}
    for r in csv.DictReader(open(B+"/runs/scores_znsm_images.csv")):
        k=r['folder']+"/"+r['file']; H[k]=hashlib.md5(open(os.path.join(ZR,r['folder'],r['file']),'rb').read()).hexdigest()
    json.dump(H,open(hp,"w"))
print(len(H))


# %% [cell 72]
def auroc(p,n):
    p=np.asarray(p);n=np.asarray(n); return ((p[:,None]>n[None,:]).sum()+0.5*(p[:,None]==n[None,:]).sum())/(len(p)*len(n))
def topk(r,k=10):
    l=sorted(ast.literal_eval(r['top50_conf']) if r['top50_conf'] else [],reverse=True)[:k]; return float(np.mean(l)) if l else 0.0
allrows=list(csv.DictReader(open(B+"/runs/scores_znsm_images_y11s1280_rectF.csv")))
lab=collections.defaultdict(set)
for r in allrows: lab[H[r['folder']+"/"+r['file']]].add(r['positive'])
BAD={h for h,s in lab.items() if len(s)==2}; print("conflicting groups",len(BAD))
ids249=[str(i) for i in np.load(B+"/runs/crc_mendeley_curves.npz",allow_pickle=True)['ids']]
def iou(a,b):
    ax0,ay0,ax1,ay1=a[0]-a[2]/2,a[1]-a[3]/2,a[0]+a[2]/2,a[1]+a[3]/2
    bx0,by0,bx1,by1=b[0]-b[2]/2,b[1]-b[3]/2,b[0]+b[2]/2,b[1]+b[3]/2
    iw=max(0,min(ax1,bx1)-max(ax0,bx0)); ih=max(0,min(ay1,by1)-max(ay0,by0)); I=iw*ih
    return I/(a[2]*a[3]+b[2]*b[3]-I+1e-12)
def gt(iid):
    for sp in ("val","test"):
        p=f"{YM}/labels/{sp}/{iid}.txt"
        if os.path.exists(p): return [list(map(float,l.split()[1:5])) for l in open(p) if l.strip()]
lam=np.round(np.arange(0,0.6001,0.001),3)
def analyse(tag):
    out={}
    det=collections.defaultdict(list)
    for r in csv.DictReader(open(B+f"/runs/scores_mendeley_boxes{tag}_rectF.csv")):
        if r['split'] in('val','test'): det[r['image_id']].append((float(r['cx']),float(r['cy']),float(r['w']),float(r['h']),float(r['conf'])))
    # CRC
    L=[]
    for i in ids249:
        cov=np.array([max([d[4] for d in det.get(i,[]) if iou(gb,d[:4])>=0.5],default=-1.0) for gb in gt(i)])
        L.append([(cov<l).mean() for l in lam])
    L=np.array(L); out['floor']=L[:,0].mean(); rg=np.random.default_rng(0)
    for a in (0.1,0.2):
        fe=[];ls=[]
        for _ in range(2000):
            idx=rg.permutation(len(L)); c,t=idx[:len(L)//2],idx[len(L)//2:]; m=len(c)
            ok=(m/(m+1))*L[c].mean(0)+1/(m+1)<=a; j=np.where(ok)[0].max() if ok.any() else 0
            fe.append(ok.any()); ls.append(L[t][:,j].mean())
        out[f'crc{a}']=(np.mean(ls),np.mean(fe))
    # source threshold
    sm=np.sort([np.mean(sorted([d[4] for d in det.get(i,[])],reverse=True)[:10]) if det.get(i) else 0.0 for i in ids249])
    tau={a:sm[int(np.floor(a*250))-1] for a in (0.05,0.1)}
    # clean target sets
    rows={r['folder']+"/"+r['file']:r for r in csv.DictReader(open(B+f"/runs/scores_znsm_images{tag}_rectF.csv"))}
    sets={}
    for mic in ("Microscope-1","Microscope-2","Microscope-3"):
        P={};N={};PM={};NM={}
        for k,r in sorted(rows.items()):
            if r['microscope']!=mic or r['category']=='Autofocus' or H[k] in BAD: continue
            (P if r['positive']=='1' else N).setdefault(H[k],topk(r)); (PM if r['positive']=='1' else NM).setdefault(H[k],float(r['max_conf']))
        p=np.array(list(P.values())); n=np.array(list(N.values())); sets[mic]=(p,n)
        out[f'{mic}_n']=(len(p),len(n))
        for a in (0.05,0.1): out[f'{mic}_src{a}']=float(np.mean(p<tau[a]))
        if len(n)>=30:
            out[f'{mic}_auroc']=auroc(p,n); out[f'{mic}_auroc_max']=auroc(np.array(list(PM.values())),np.array(list(NM.values())))
            rgb=np.random.default_rng(5)
            out[f'{mic}_auroc_ci']=tuple(np.percentile([auroc(p[rgb.integers(len(p),size=len(p))],n[rgb.integers(len(n),size=len(n))]) for _ in range(2000)],[2.5,97.5]))
    # recalibration, three-way, single threshold
    rg=np.random.default_rng(2)
    for mic,(p,n) in sets.items():
        for a in (0.05,0.1):
            kl=int(np.floor(a*21)); v=[]
            for _ in range(10000):
                idx=rg.permutation(len(p)); v.append(np.mean(p[idx[20:]]<np.sort(p[idx[:20]])[kl-1]))
            out[f'{mic}_tgt{a}']=(np.mean(v),np.percentile(v,5),np.percentile(v,95))
            if len(n)>=30:
                kh=int(np.ceil((1-a)*21)); M_=[];F_=[];RP=[];RN=[];SS=[];SP=[]
                rg2=np.random.default_rng(11)
                for _ in range(10000):
                    ip=rg2.permutation(len(p)); inn=rg2.permutation(len(n))
                    lo=np.sort(p[ip[:20]])[kl-1]; hi=max(np.sort(n[inn[:20]])[kh-1],lo); tp=p[ip[20:]]; tn=n[inn[20:]]
                    M_.append(np.mean(tp<lo)); F_.append(np.mean(tn>=hi)); RP.append(np.mean((tp>=lo)&(tp<hi))); RN.append(np.mean((tn>=lo)&(tn<hi)))
                    SS.append(np.mean(tp>=lo)); SP.append(np.mean(n<lo))
                M_,F_,RP,RN=map(np.array,(M_,F_,RP,RN))
                out[f'{mic}_sel{a}']=dict(miss=M_.mean(),fp=F_.mean(),refer_pos=RP.mean(),refer_neg=RN.mean(),
                    p_miss_gt=(M_>a).mean(),p_fp_gt=(F_>a).mean(),miss95=np.percentile(M_,95),fp95=np.percentile(F_,95),rn5=np.percentile(RN,5),rn95=np.percentile(RN,95))
                out[f'{mic}_single{a}']=(np.mean(SS),np.mean(SP))
    # quality gate
    hs=np.load(B+"/runs/znsm_hash_sharp.npz",allow_pickle=True); SH={str(f):float(s) for f,s in zip(hs['files'],hs['sharp'])}
    for mic in ("Microscope-1","Microscope-2","Microscope-3"):
        seen=set(); rd=[]
        for k,r in sorted(rows.items()):
            if r['microscope']==mic and r['category']!='Autofocus' and H[k] not in BAD and H[k] not in seen: seen.add(H[k]); rd.append(k)
        af=[k for k,r in rows.items() if r['microscope']==mic and r['category']=='Autofocus']
        out[f'{mic}_qg']=[auroc([f(k) for k in rd],[f(k) for k in af]) for f in (lambda k:SH[k],lambda k:float(rows[k]['max_conf']),lambda k:float(rows[k]['n_det']))]
    return out
NEW={}
for tag,nm in (("_y11s1280","y11s"),("","y11n"),("_stainaug","stainaug")):
    NEW[nm]=analyse(tag)
    print("=====",nm)
    for k,v in NEW[nm].items():
        print(" ",k, {kk:round(float(vv),4) for kk,vv in v.items()} if isinstance(v,dict) else np.round(v,4))
json.dump({m:{k:(v if isinstance(v,dict) else (list(map(float,v)) if isinstance(v,tuple) or isinstance(v,list) else float(v))) for k,v in d.items()} for m,d in NEW.items()},open(B+"/runs/clean_results_rectF.json","w"),indent=1,default=float)


# %% [cell 73]
from sklearn.metrics import roc_auc_score
S1={}
for r in csv.DictReader(open(B+"/runs/scores_znsm_images.csv")):
    k=r['folder']+"/"+r['file']; S1[k]=hashlib.sha1(open(os.path.join(ZR,r['folder'],r['file']),'rb').read()).hexdigest()
def check(tag):
    res={}
    # CRC: vectorised IoU
    D=collections.defaultdict(list)
    with open(B+f"/runs/scores_mendeley_boxes{tag}_rectF.csv") as fh:
        for r in csv.DictReader(fh):
            if r['split'] in ('val','test'): D[r['image_id']].append([float(r[c]) for c in ('cx','cy','w','h','conf')])
    covs=[]
    for i in ids249:
        g=np.array(gt(i)); d=np.array(D.get(i,np.zeros((0,5))))
        if len(d)==0: covs.append(-np.ones(len(g))); continue
        g0=np.c_[g[:,:2]-g[:,2:4]/2,g[:,:2]+g[:,2:4]/2]; d0=np.c_[d[:,:2]-d[:,2:4]/2,d[:,:2]+d[:,2:4]/2]
        iw=np.clip(np.minimum(g0[:,None,2],d0[None,:,2])-np.maximum(g0[:,None,0],d0[None,:,0]),0,None)
        ih=np.clip(np.minimum(g0[:,None,3],d0[None,:,3])-np.maximum(g0[:,None,1],d0[None,:,1]),0,None)
        I=iw*ih; U=(g[:,2]*g[:,3])[:,None]+(d[:,2]*d[:,3])[None,:]-I; M=(I/U)>=0.5
        covs.append(np.where(M.any(1),np.max(np.where(M,d[None,:,4],-1),1),-1.0))
    res['floor']=np.mean([np.mean(c<0) for c in covs])
    grid=np.arange(601)/1000; Lm=np.array([[np.mean(c<l) for l in grid] for c in covs]); rr=np.random.default_rng(99)
    f=[];l=[]
    for _ in range(4000):
        o=rr.permutation(249); c,t=o[:124],o[124:]; ok=(124*Lm[c].mean(0)+1)/125<=0.1; j=ok.nonzero()[0][-1] if ok.any() else 0
        f.append(ok.any()); l.append(Lm[t,j].mean())
    res['crc0.1']=(np.mean(l),np.mean(f))
    # targets
    zr={r['folder']+"/"+r['file']:r for r in csv.DictReader(open(B+f"/runs/scores_znsm_images{tag}_rectF.csv"))}
    labs=collections.defaultdict(set)
    for k,r in zr.items(): labs[S1[k]].add(r['positive'])
    bad={h for h,s in labs.items() if len(s)>1}
    for mic in ("Microscope-2","Microscope-3"):
        P={};N={}
        for k in sorted(zr):
            r=zr[k]
            if r['microscope']!=mic or r['category']=='Autofocus' or S1[k] in bad: continue
            (P if r['positive']=='1' else N).setdefault(S1[k],topk(r))
        p=np.array(list(P.values())); n=np.array(list(N.values()))
        res[mic+'_auroc']=roc_auc_score(np.r_[np.ones(len(p)),np.zeros(len(n))],np.r_[p,n])
        rg=np.random.default_rng(4242)
        for a in (0.05,0.1):
            kl=int(a*21); kh=int(np.ceil((1-a)*21)); acc=np.zeros(4)
            for _ in range(10000):
                ip=rg.permutation(len(p)); inn=rg.permutation(len(n)); lo=np.sort(p[ip[:20]])[kl-1]; hi=max(np.sort(n[inn[:20]])[kh-1],lo)
                tp=p[ip[20:]]; tn=n[inn[20:]]; acc+=[np.mean(tp<lo),np.mean(tn>=hi),np.mean((tp>=lo)&(tp<hi)),np.mean((tn>=lo)&(tn<hi))]
            res[f'{mic}_sel{a}']=acc/10000
    return res
for tag,nm in (("_y11s1280","y11s"),("","y11n"),("_stainaug","stainaug")):
    c=check(tag); n_=NEW[nm]; md=0
    print("==",nm,"floor %.4f vs %.4f | crc0.1 %.4f/%.3f vs %.4f/%.3f"%(c['floor'],n_['floor'],*c['crc0.1'],*n_['crc0.1']))
    for mic in ("Microscope-2","Microscope-3"):
        print("  ",mic,"AUROC %.4f vs %.4f"%(c[mic+'_auroc'],n_[mic+'_auroc']))
        for a in (0.05,0.1):
            s=n_[f'{mic}_sel{a}']; v=np.array([s['miss'],s['fp'],s['refer_pos'],s['refer_neg']]); d=np.abs(c[f'{mic}_sel{a}']-v).max(); md=max(md,d)
            print("    a",a,"indep",np.round(c[f'{mic}_sel{a}'],3),"main",np.round(v,3),"max diff %.3f"%d)


# %% [cell 74]
Y=NEW["y11s"]
f1=[]
for mic in ("Microscope-1","Microscope-2","Microscope-3"):
    for a in (0.05,0.1):
        m_,p5,p95=Y[f'{mic}_tgt{a}']; f1.append(dict(alpha=a,microscope=mic,n_pos=Y[f'{mic}_n'][0],source_miss=round(Y[f'{mic}_src{a}'],4),target_mean=round(m_,4),target_p5=round(p5,4),target_p95=round(p95,4)))
f1.sort(key=lambda d:(d['microscope'],d['alpha']))
with open(B+"/figures/fig1_data.csv","w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=list(f1[0])); w.writeheader(); w.writerows(f1)
with open(B+"/figures/fig2_data.csv","w",newline="") as fh:
    w=csv.writer(fh); w.writerow(["model","microscope","alpha","miss","fp","refer_pos","refer_neg","pos_auto","neg_auto"])
    for nm,tagn in (("y11s","y11s1280"),("y11n","baseline"),("stainaug","stainaug")):
        for mic in ("Microscope-2","Microscope-3"):
            for a in (0.05,0.1):
                s=NEW[nm][f'{mic}_sel{a}']; w.writerow([tagn,mic,a]+[round(float(x),4) for x in (s['miss'],s['fp'],s['refer_pos'],s['refer_neg'],1-s['miss']-s['refer_pos'],1-s['fp']-s['refer_neg'])])
print(open(B+"/figures/fig1_data.csv").read()); print(open(B+"/figures/fig2_data.csv").read())


# %% [cell 75]
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
try:
    exec(open(os.environ["CS_PLUGINS"] + "/claude-science/skills/sci-core-figure-style/kernel.py", "rb").read())
except (KeyError, OSError):
    print("figure helpers not loaded")
    apply_figure_style = set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = lambda *a, **k: {}
apply_figure_style(sizes=(9, 8, 7))
f1r=list(csv.DictReader(open(B+"/figures/fig1_data.csv")))
# Shows: Fig 2 (transfer): dot plot, microscopes 1-3 across, share of positive images missed up; source-calibrated vs 20-image target-calibrated threshold, YOLO11s. Source misses 0.17-0.31 at alpha 0.05 and 0.24-0.42 at 0.10; target 0.046-0.048 and 0.094-0.096.
# Changed: detections regenerated with square letterbox inputs (rect=False), as in training.
# Methods: fig1_transfer.png
# 1. Detections of YOLO11s (1,280 px) with rect=False; image score = mean of the ten highest confidences; autofocus frames excluded.
# 2. ZNSM-iDB files grouped by byte identity; groups holding both positive and negative labels removed; one file per group.
# 3. Source threshold: class-conditional conformal lower threshold on 249 positive Mendeley validation/test images.
# 4. Target threshold: same rule on 20 random positive target images; miss evaluated on the remaining positives; mean and 5th-95th percentile over 10,000 draws.
fig,axes=plt.subplots(1,2,figsize=(7.0,2.7),sharey=True); fig.subplots_adjust(wspace=0.08)
for ax,a,L in zip(axes,("0.05","0.1"),"ab"):
    rr=[r for r in f1r if r['alpha']==a]; x=np.arange(3)
    ax.plot(x-0.12,[float(r['source_miss']) for r in rr],"o",mfc="white",mec="#B2182B",mew=1.6,ms=7,ls="none",label="Threshold calibrated on source (Mendeley)")
    m_=np.array([float(r['target_mean']) for r in rr]); lo=m_-np.array([float(r['target_p5']) for r in rr]); hi=np.array([float(r['target_p95']) for r in rr])-m_
    ax.errorbar(x+0.12,m_,yerr=[lo,hi],fmt="s",color="#2166AC",ms=6,capsize=3,lw=1.3,label="Threshold calibrated on 20 target images (5th–95th pct.)")
    ax.axhline(float(a),ls="--",color="#6B6B6B",lw=1); ax.text(0.62,float(a)+0.012,f"target α = {float(a):.2f}",ha="center",fontsize=7,color="#6B6B6B")
    ax.set_xticks(x); ax.set_xticklabels(["Microscope 1","Microscope 2","Microscope 3"]); ax.set_xlim(-0.5,2.5); ax.set_ylim(0,0.5)
    ax.set_title(f"Target miss rate α = {float(a):.2f}",loc="left"); panel_letter(ax,L,dx=-0.2 if L=="a" else -0.06)
axes[0].set_ylabel("Positive images missed"); goodness_arrow(axes[0],"lower = better")
h,l=axes[0].get_legend_handles_labels(); fig.legend(h,l,loc="lower center",ncol=2,frameon=False,fontsize=8,bbox_to_anchor=(0.5,-0.1))
fig.savefig(B+"/figures/fig1_transfer.png"); check_figure(fig,B+"/figures/fig1_transfer.png",final_width_in=7.2,min_pt=7); plt.close(fig)

f2r=[r for r in csv.DictReader(open(B+"/figures/fig2_data.csv")) if r['model']=='y11s1280']
# Shows: Fig 3 (three-way rule): stacked bars, share of images, positives and negatives of microscopes 2 and 3, YOLO11s, alpha=beta 0.05 and 0.10. Errors 4.7-9.6%; negatives referred 43-66% (0.05) and 16-32% (0.10).
# Changed: detections regenerated with square letterbox inputs (rect=False), as in training.
# Methods: fig2_threeway.png
# 1. YOLO11s (1,280 px) detections with rect=False; image score = mean of top-10 confidences; autofocus excluded; conflict-free, deduplicated ZNSM-iDB set.
# 2. Lower threshold from 20 positive and upper threshold from 20 negative target images, class-conditional conformal.
# 3. Below lower = negative, at or above upper = positive, otherwise referred to a microscopist.
# 4. Bars: mean share over 10,000 draws, evaluated on images not used for calibration.
C_OK,C_REF,C_ERR="#2166AC","#BDBDBD","#D6604D"
labels=["Microscope 2\npositive images","Microscope 2\nnegative images","Microscope 3\npositive images","Microscope 3\nnegative images"]
fig,axes=plt.subplots(1,2,figsize=(7.0,2.7),sharey=True); fig.subplots_adjust(wspace=0.14)
for ax,a,L in zip(axes,("0.05","0.1"),"ab"):
    rr={r['microscope']:r for r in f2r if r['alpha']==a}; segs=[]
    for mic in ("Microscope-2","Microscope-3"):
        r=rr[mic]; segs+=[(float(r['pos_auto']),float(r['refer_pos']),float(r['miss'])),(float(r['neg_auto']),float(r['refer_neg']),float(r['fp']))]
    y=np.arange(4)[::-1]
    for yi,(ok,ref,err) in zip(y,segs):
        ax.barh(yi,ok,color=C_OK,height=0.62); ax.barh(yi,ref,left=ok,color=C_REF,height=0.62)
        ax.barh(yi,err,left=ok+ref,color=C_ERR,height=0.62,hatch="////",edgecolor="white",lw=0)
        if ok>=0.08: ax.text(ok/2,yi,f"{ok*100:.0f}%",ha="center",va="center",color="white",fontsize=7)
        if ref>=0.08: ax.text(ok+ref/2,yi,f"{ref*100:.0f}%",ha="center",va="center",color="black",fontsize=7)
    ax.set_yticks(y); ax.set_yticklabels(labels); ax.set_xlim(0,1); ax.set_xticks([0,.25,.5,.75,1]); ax.set_xticklabels(["0","25","50","75","100"])
    ax.set_xlabel("Share of images (%)"); ax.set_title(f"α = β = {float(a):.2f}",loc="left"); panel_letter(ax,L,dx=-0.42 if L=="a" else -0.05)
fig.legend(handles=[Patch(color=C_OK,label="Decided automatically, correct"),Patch(color=C_REF,label="Referred to microscopist"),Patch(facecolor=C_ERR,hatch="////",edgecolor="white",label="Decided automatically, wrong")],loc="lower center",ncol=3,frameon=False,fontsize=8,bbox_to_anchor=(0.55,-0.14))
fig.savefig(B+"/figures/fig2_threeway.png"); check_figure(fig,B+"/figures/fig2_threeway.png",final_width_in=7.2,min_pt=7); plt.close(fig)


# %% [cell 76]
from scipy.stats import beta as BETA
def sets_for(tag):
    rows={r['folder']+"/"+r['file']:r for r in csv.DictReader(open(B+f"/runs/scores_znsm_images{tag}_rectF.csv"))}
    out={}
    for mic in ("Microscope-1","Microscope-2","Microscope-3"):
        P={};N={}
        for k,r in sorted(rows.items()):
            if r['microscope']!=mic or r['category']=='Autofocus' or H[k] in BAD: continue
            (P if r['positive']=='1' else N).setdefault(H[k],topk(r))
        out[mic]=(np.array(list(P.values())),np.array(list(N.values())))
    return out
SY=sets_for("_y11s1280")
DELTA=0.10
def k_lo(a,m,pac):
    if not pac: return int(np.floor(a*(m+1)))
    ks=[k for k in range(1,m+1) if BETA.sf(a,k,m-k+1)<=DELTA]   # P(miss>a)<=delta
    return max(ks) if ks else 0
def k_hi(b,m,pac):
    if not pac: return int(np.ceil((1-b)*(m+1)))
    ks=[k for k in range(1,m+1) if BETA.sf(b,m-k+1,k)<=DELTA]   # P(fp>b)<=delta
    return min(ks) if ks else m+1
print("min m for a PAC lower threshold: a=.05 ->",next(m for m in range(1,500) if k_lo(.05,m,True)>=1),"; a=.10 ->",next(m for m in range(1,500) if k_lo(.1,m,True)>=1))
rg=np.random.default_rng(21); curve=[]
# positives-only (sensitivity guarantee), all microscopes
for mic,(p,n) in SY.items():
    for a in (0.05,0.1):
        for m in (10,20,30,40,50,75,100):
            for pac in (False,True):
                kl=k_lo(a,m,pac); v=[]
                for _ in range(5000):
                    idx=rg.permutation(len(p)); lo=np.sort(p[idx[:m]])[kl-1] if kl>=1 else -np.inf
                    v.append(np.mean(p[idx[m:]]<lo))
                v=np.array(v); curve.append(dict(kind="lower",microscope=mic,alpha=a,m=m,rule="PAC" if pac else "marginal",k=kl,mean_miss=v.mean(),p_exceed=(v>a).mean(),q95=np.percentile(v,95),auto_neg_possible=int(kl>=1)))
# three-way, M2 and M3
tw=[]
for mic in ("Microscope-2","Microscope-3"):
    p,n=SY[mic]
    for a in (0.05,0.1):
        for m in ((10,15,20,25,30) if mic=="Microscope-2" else (10,20,30,40)):
            for pac in (False,True):
                kl=k_lo(a,m,pac); kh=k_hi(a,m,pac); A=[]
                for _ in range(5000):
                    ip=rg.permutation(len(p)); inn=rg.permutation(len(n))
                    lo=np.sort(p[ip[:m]])[kl-1] if kl>=1 else -np.inf
                    hi=np.sort(n[inn[:m]])[kh-1] if kh<=m else np.inf; hi=max(hi,lo)
                    tp=p[ip[m:]]; tn=n[inn[m:]]
                    A.append([np.mean(tp<lo),np.mean(tn>=hi),np.mean((tp>=lo)&(tp<hi)),np.mean((tn>=lo)&(tn<hi))])
                A=np.array(A)
                tw.append(dict(microscope=mic,alpha=a,m=m,rule="PAC" if pac else "marginal",k_lo=kl,k_hi=kh,miss=A[:,0].mean(),p_miss_gt=(A[:,0]>a).mean(),fp=A[:,1].mean(),p_fp_gt=(A[:,1]>a).mean(),refer_pos=A[:,2].mean(),refer_neg=A[:,3].mean(),n_test_neg=len(n)-m))
for fn,rows_ in (("calsize_lower.csv",curve),("calsize_threeway.csv",tw)):
    with open(B+"/runs/"+fn,"w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows_[0])); w.writeheader(); w.writerows([{k:(round(v,4) if isinstance(v,float) else v) for k,v in r.items()} for r in rows_])
for r in curve:
    if r['microscope']=="Microscope-3" or r['m'] in (20,50,100): print({k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items()})
print("---- three-way")
for r in tw: print({k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items()})


# %% [cell 77]
for r in csv.DictReader(open(B+"/runs/calsize_lower.csv")):
    print(r['microscope'][-1],r['alpha'],r['m'],r['rule'][:4],"k",r['k'],"mean",r['mean_miss'],"P>a",r['p_exceed'],"q95",r['q95'])


# %% [cell 78]
test_ids=[i for i in ids249 if os.path.exists(f"{YM}/labels/test/{i}.txt")]; val_ids=[i for i in ids249 if i not in test_ids]
print("positive test images",len(test_ids),"val",len(val_ids))
def crc_pool(tag,pool,nsplit=2000):
    det=collections.defaultdict(list)
    for r in csv.DictReader(open(B+f"/runs/scores_mendeley_boxes{tag}_rectF.csv")):
        if r['split'] in('val','test'): det[r['image_id']].append((float(r['cx']),float(r['cy']),float(r['w']),float(r['h']),float(r['conf'])))
    L=[]
    for i in pool:
        cov=np.array([max([d[4] for d in det.get(i,[]) if iou(gb,d[:4])>=0.5],default=-1.0) for gb in gt(i)])
        L.append([(cov<l).mean() for l in lam])
    L=np.array(L); rg=np.random.default_rng(0); out={"floor":L[:,0].mean()}
    for a in (0.1,0.2):
        fe=[];ls=[]
        for _ in range(nsplit):
            idx=rg.permutation(len(L)); c,t=idx[:len(L)//2],idx[len(L)//2:]; m=len(c)
            ok=(m/(m+1))*L[c].mean(0)+1/(m+1)<=a; j=np.where(ok)[0].max() if ok.any() else 0
            fe.append(ok.any()); ls.append(L[t][:,j].mean())
        out[a]=(round(np.mean(ls),4),round(np.mean(fe),3))
    return out, L
crc_rows=[]
for tag,nm in (("_y11s1280","y11s"),("","y11n"),("_stainaug","stainaug")):
    o,_=crc_pool(tag,test_ids); ov,Lv=crc_pool(tag,val_ids,nsplit=10); _,Lt=crc_pool(tag,test_ids,nsplit=10)
    print(nm,"TEST-only: floor %.4f | a0.1 miss/feasible %s | a0.2 %s"%(o['floor'],o[0.1],o[0.2]),"|| floor val %.4f vs test %.4f"%(Lv[:,0].mean(),Lt[:,0].mean()))
    crc_rows.append(dict(model=nm,pool="test_only",n=len(test_ids),floor=round(o['floor'],4),miss_a0_1=o[0.1][0],feasible_a0_1=o[0.1][1],miss_a0_2=o[0.2][0],feasible_a0_2=o[0.2][1],floor_val_images=round(Lv[:,0].mean(),4)))
with open(B+"/runs/crc_test_only.csv","w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=list(crc_rows[0])); w.writeheader(); w.writerows(crc_rows)


# %% [cell 79]
apply_figure_style(sizes=(9, 8, 7))
cl=list(csv.DictReader(open(B+"/runs/calsize_lower.csv")))
agg=collections.defaultdict(list)
for r in cl: agg[(float(r['alpha']),int(r['m']),r['rule'])].append((int(r['k']),float(r['p_exceed'])))
for key in sorted(agg): print(key,[x for x in agg[key]])
# Shows: Fig 4 (calibration size): line plot, calibration images per microscope across, share of single calibrations whose realised miss rate exceeds alpha up; average rule vs PAC rule (delta 0.10), YOLO11s, alpha 0.05 and 0.10. Average rule exceeds in 22-47% of calibrations; PAC 2-9%, available only from 45 (alpha 0.05) and 30 (alpha 0.10) images on the grid.
# Methods: fig3_calsize.png
# 1. YOLO11s (1,280 px) detections with rect=False; image score = mean of top-10 confidences; conflict-free, deduplicated positive ZNSM-iDB images of microscopes 1-3.
# 2. For m calibration images, lower threshold = k-th smallest positive score; average rule k = floor(alpha(m+1)); PAC rule: largest k with P(Beta(k, m-k+1) > alpha) <= 0.10.
# 3. Each point: share of 5,000 random calibration sets whose miss rate on the remaining positives exceeds alpha; line = mean over the three microscopes, bar = range.
# 4. Where k = 0 the rule declares no image negative; those sizes are shaded and have no point.
fig,axes=plt.subplots(1,2,figsize=(7.0,2.7),sharey=True); fig.subplots_adjust(wspace=0.08)
COL={"marginal":"#B2182B","PAC":"#2166AC"}; LAB={"marginal":"Average guarantee (standard conformal)","PAC":"Calibration-conditional guarantee (δ = 0.10)"}
for ax,a,L in zip(axes,(0.05,0.1),"ab"):
    mmin=next(m for m in range(1,500) if k_lo(a,m,True)>=1)
    ax.axvspan(0,mmin,color="#EEEEEE",lw=0)
    ax.text(mmin/2,0.53,"no automatic\nnegatives (PAC)",ha="center",va="top",fontsize=7,color="#6B6B6B")
    for rule,mk in (("marginal","o"),("PAC","s")):
        ms=[];ys=[];lo=[];hi=[]
        for m in (10,20,30,40,50,75,100):
            v=agg[(a,m,rule)]
            if v[0][0]==0: continue
            e=np.array([x[1] for x in v]); ms.append(m); ys.append(e.mean()); lo.append(e.mean()-e.min()); hi.append(e.max()-e.mean())
        ax.errorbar(ms,ys,yerr=[lo,hi],fmt=mk+"-",color=COL[rule],ms=5,lw=1.3,capsize=2,label=LAB[rule])
    ax.axhline(0.10,ls="--",color="#6B6B6B",lw=1); ax.text(102,0.112,"δ = 0.10",ha="right",fontsize=7,color="#6B6B6B")
    ax.set_xlim(0,105); ax.set_ylim(0,0.55); ax.set_xlabel("Calibration images per microscope (m)")
    ax.set_title(f"Target miss rate α = {a:.2f}",loc="left"); panel_letter(ax,L,dx=-0.2 if L=="a" else -0.06)
axes[0].set_ylabel("Calibrations with miss rate > α"); goodness_arrow(axes[0],"lower = better",loc="upper right")
h,l=axes[0].get_legend_handles_labels(); fig.legend(h,l,loc="lower center",ncol=2,frameon=False,fontsize=8,bbox_to_anchor=(0.5,-0.12))
fig.savefig(B+"/figures/fig3_calsize.png"); check_figure(fig,B+"/figures/fig3_calsize.png",final_width_in=7.2,min_pt=7); plt.close(fig)


# %% [cell 80]
# Shows: Fig 4 (calibration size): line plot, calibration images per microscope across, share of single calibrations whose realised miss rate exceeds alpha up; average rule vs PAC rule (delta 0.10), YOLO11s, alpha 0.05 and 0.10. Average rule exceeds in 22-47% of calibrations; PAC 2-9%, available only from 45 (alpha 0.05) and 22 (alpha 0.10) images.
# Changed: shaded-region label moved off the axis line.
# Methods: fig3_calsize.png
# 1. YOLO11s (1,280 px) detections with rect=False; image score = mean of top-10 confidences; conflict-free, deduplicated positive ZNSM-iDB images of microscopes 1-3.
# 2. For m calibration images, lower threshold = k-th smallest positive score; average rule k = floor(alpha(m+1)); PAC rule: largest k with P(Beta(k, m-k+1) > alpha) <= 0.10.
# 3. Each point: share of 5,000 random calibration sets whose miss rate on the remaining positives exceeds alpha; line = mean over the three microscopes, bar = range.
# 4. Where k = 0 the rule declares no image negative; those sizes are shaded (PAC) or have no point.
fig,axes=plt.subplots(1,2,figsize=(7.0,2.7),sharey=True); fig.subplots_adjust(wspace=0.08)
for ax,a,L in zip(axes,(0.05,0.1),"ab"):
    mmin=next(m for m in range(1,500) if k_lo(a,m,True)>=1)
    ax.axvspan(0,mmin,color="#EEEEEE",lw=0)
    ax.text(mmin-1.5,0.53,"PAC rule: no\nautomatic negatives",ha="right",va="top",fontsize=7,color="#6B6B6B")
    for rule,mk in (("marginal","o"),("PAC","s")):
        ms=[];ys=[];lo=[];hi=[]
        for m in (10,20,30,40,50,75,100):
            v=agg[(a,m,rule)]
            if v[0][0]==0: continue
            e=np.array([x[1] for x in v]); ms.append(m); ys.append(e.mean()); lo.append(e.mean()-e.min()); hi.append(e.max()-e.mean())
        ax.errorbar(ms,ys,yerr=[lo,hi],fmt=mk+"-",color=COL[rule],ms=5,lw=1.3,capsize=2,label=LAB[rule])
    ax.axhline(0.10,ls="--",color="#6B6B6B",lw=1); ax.text(102,0.112,"δ = 0.10",ha="right",fontsize=7,color="#6B6B6B")
    ax.set_xlim(0,105); ax.set_ylim(0,0.55); ax.set_xlabel("Calibration images per microscope (m)")
    ax.set_title(f"Target miss rate α = {a:.2f}",loc="left"); panel_letter(ax,L,dx=-0.2 if L=="a" else -0.06)
axes[0].set_ylabel("Calibrations with miss rate > α"); goodness_arrow(axes[0],"lower = better",loc="upper right")
h,l=axes[0].get_legend_handles_labels(); fig.legend(h,l,loc="lower center",ncol=2,frameon=False,fontsize=8,bbox_to_anchor=(0.5,-0.12))
fig.savefig(B+"/figures/fig3_calsize.png"); check_figure(fig,B+"/figures/fig3_calsize.png",final_width_in=7.2,min_pt=7); plt.close(fig)


# %% [cell 81]
# Shows: Fig 4 (calibration size): line plot, calibration images per microscope across, share of single calibrations whose realised miss rate exceeds alpha up; average rule vs PAC rule (delta 0.10), YOLO11s, alpha 0.05 and 0.10. Average rule exceeds in 22-47% of calibrations; PAC 2-9%, available only from 45 (alpha 0.05) and 22 (alpha 0.10) images.
# Changed: shaded region explained in the legend instead of inside the panels.
# Methods: fig3_calsize.png
# 1. YOLO11s (1,280 px) detections with rect=False; image score = mean of top-10 confidences; conflict-free, deduplicated positive ZNSM-iDB images of microscopes 1-3.
# 2. For m calibration images, lower threshold = k-th smallest positive score; average rule k = floor(alpha(m+1)); PAC rule: largest k with P(Beta(k, m-k+1) > alpha) <= 0.10.
# 3. Each point: share of 5,000 random calibration sets whose miss rate on the remaining positives exceeds alpha; line = mean over the three microscopes, bar = range.
# 4. Where k = 0 the rule declares no image negative; those sizes are shaded (PAC) or have no point.
fig,axes=plt.subplots(1,2,figsize=(7.0,2.7),sharey=True); fig.subplots_adjust(wspace=0.08)
for ax,a,L in zip(axes,(0.05,0.1),"ab"):
    mmin=next(m for m in range(1,500) if k_lo(a,m,True)>=1)
    ax.axvspan(0,mmin,color="#EEEEEE",lw=0)
    for rule,mk in (("marginal","o"),("PAC","s")):
        ms=[];ys=[];lo=[];hi=[]
        for m in (10,20,30,40,50,75,100):
            v=agg[(a,m,rule)]
            if v[0][0]==0: continue
            e=np.array([x[1] for x in v]); ms.append(m); ys.append(e.mean()); lo.append(e.mean()-e.min()); hi.append(e.max()-e.mean())
        ax.errorbar(ms,ys,yerr=[lo,hi],fmt=mk+"-",color=COL[rule],ms=5,lw=1.3,capsize=2,label=LAB[rule])
    ax.axhline(0.10,ls="--",color="#6B6B6B",lw=1); ax.text(102,0.112,"δ = 0.10",ha="right",fontsize=7,color="#6B6B6B")
    ax.set_xlim(0,105); ax.set_ylim(0,0.55); ax.set_xlabel("Calibration images per microscope (m)")
    ax.set_title(f"Target miss rate α = {a:.2f}",loc="left"); panel_letter(ax,L,dx=-0.2 if L=="a" else -0.06)
axes[0].set_ylabel("Calibrations with miss rate > α"); goodness_arrow(axes[0],"lower = better",loc="upper right")
h,l=axes[0].get_legend_handles_labels(); h.append(Patch(color="#EEEEEE")); l.append("Too few images for the conditional rule")
fig.legend(h,l,loc="lower center",ncol=3,frameon=False,fontsize=7,bbox_to_anchor=(0.5,-0.12))
fig.savefig(B+"/figures/fig3_calsize.png"); check_figure(fig,B+"/figures/fig3_calsize.png",final_width_in=7.2,min_pt=7); plt.close(fig)


# %% [cell 82]
# Shows: Fig 4 (calibration size): line plot, calibration images per microscope across, share of single calibrations whose realised miss rate exceeds alpha up; average rule vs PAC rule (delta 0.10), YOLO11s, alpha 0.05 and 0.10. Average rule exceeds in 22-47% of calibrations; PAC 2-9%, available only from 45 (alpha 0.05) and 22 (alpha 0.10) images.
# Changed: legend in two rows so the figure fits a page width.
# Methods: fig3_calsize.png
# 1. YOLO11s (1,280 px) detections with rect=False; image score = mean of top-10 confidences; conflict-free, deduplicated positive ZNSM-iDB images of microscopes 1-3.
# 2. For m calibration images, lower threshold = k-th smallest positive score; average rule k = floor(alpha(m+1)); PAC rule: largest k with P(Beta(k, m-k+1) > alpha) <= 0.10.
# 3. Each point: share of 5,000 random calibration sets whose miss rate on the remaining positives exceeds alpha; line = mean over the three microscopes, bar = range.
# 4. Where k = 0 the rule declares no image negative; those sizes are shaded (PAC) or have no point.
fig,axes=plt.subplots(1,2,figsize=(7.0,2.9),sharey=True); fig.subplots_adjust(wspace=0.08)
for ax,a,L in zip(axes,(0.05,0.1),"ab"):
    mmin=next(m for m in range(1,500) if k_lo(a,m,True)>=1)
    ax.axvspan(0,mmin,color="#EEEEEE",lw=0)
    for rule,mk in (("marginal","o"),("PAC","s")):
        ms=[];ys=[];lo=[];hi=[]
        for m in (10,20,30,40,50,75,100):
            v=agg[(a,m,rule)]
            if v[0][0]==0: continue
            e=np.array([x[1] for x in v]); ms.append(m); ys.append(e.mean()); lo.append(e.mean()-e.min()); hi.append(e.max()-e.mean())
        ax.errorbar(ms,ys,yerr=[lo,hi],fmt=mk+"-",color=COL[rule],ms=5,lw=1.3,capsize=2,label=LAB[rule])
    ax.axhline(0.10,ls="--",color="#6B6B6B",lw=1); ax.text(102,0.112,"δ = 0.10",ha="right",fontsize=7,color="#6B6B6B")
    ax.set_xlim(0,105); ax.set_ylim(0,0.55); ax.set_xlabel("Calibration images per microscope (m)")
    ax.set_title(f"Target miss rate α = {a:.2f}",loc="left"); panel_letter(ax,L,dx=-0.2 if L=="a" else -0.06)
axes[0].set_ylabel("Calibrations with miss rate > α"); goodness_arrow(axes[0],"lower = better",loc="upper right")
h,l=axes[0].get_legend_handles_labels(); h.append(Patch(color="#EEEEEE")); l.append("Too few images for the conditional rule")
fig.legend(h,l,loc="lower center",ncol=2,frameon=False,fontsize=8,bbox_to_anchor=(0.5,-0.16))
fig.savefig(B+"/figures/fig3_calsize.png"); check_figure(fig,B+"/figures/fig3_calsize.png",final_width_in=7.2,min_pt=7); plt.close(fig)


# %% [cell 83]
print({n:(n in globals()) for n in ("analyse","H","BAD","ids249","NEW","topk","auroc","gt","lam","iou")})

# %% [cell 84]
B_REAL="/mnt/user-data/folders/paper4"
alias=CACHE+"/seed_alias"; os.makedirs(alias+"/runs",exist_ok=True)
for s in (1,2):
    for kind in ("mendeley_boxes","znsm_images"):
        dst=f"{alias}/runs/scores_{kind}_y11s1280_s{s}_rectF.csv"
        if not os.path.exists(dst): os.symlink(f"{B_REAL}/runs/scores_{kind}_y11s1280_s{s}.csv",dst)
for f in ("crc_mendeley_curves.npz","znsm_hash_sharp.npz"):
    if not os.path.exists(f"{alias}/runs/{f}"): os.symlink(f"{B_REAL}/runs/{f}",f"{alias}/runs/{f}")
B=alias
try:
    for s in (1,2):
        NEW[f"y11s_s{s}"]=analyse(f"_y11s1280_s{s}")
finally:
    B=B_REAL
keys=["floor","crc0.1","Microscope-2_auroc","Microscope-3_auroc","Microscope-1_src0.05","Microscope-2_src0.05","Microscope-3_src0.05"]
for nm in ("y11s","y11s_s1","y11s_s2"):
    d=NEW[nm]; print(nm,{k:np.round(d[k],3) for k in keys})
    for mic in ("Microscope-2","Microscope-3"):
        for a in (0.05,0.1):
            s_=d[f"{mic}_sel{a}"]; print("   ",mic,a,"miss %.3f fp %.3f refer_pos %.3f refer_neg %.3f"%(s_['miss'],s_['fp'],s_['refer_pos'],s_['refer_neg']))


# %% [cell 85]
# (1) CSV AP50 vs model.val for seeds
for s in (1,2):
    print("seed",s,"AP50 from CSV:",ap50_from_csv(f"_y11s1280_s{s}")[0],"| val:",round(json.load(open(B+f"/runs/y11s1280_s{s}_summary.json"))["test_mAP50"],3))
# independent implementation (sha1, sklearn, vectorised CRC) on seeds via alias
B=alias
try:
    for s in (1,2):
        c=check(f"_y11s1280_s{s}"); n_=NEW[f"y11s_s{s}"]; md=0
        for mic in ("Microscope-2","Microscope-3"):
            md=max(md,abs(c[mic+'_auroc']-n_[mic+'_auroc']))
            for a in (0.05,0.1):
                s_=n_[f'{mic}_sel{a}']; md=max(md,np.abs(c[f'{mic}_sel{a}']-np.array([s_['miss'],s_['fp'],s_['refer_pos'],s_['refer_neg']])).max())
        print("seed",s,"independent check: floor %.4f vs %.4f | crc0.1 %s vs %s | max diff AUROC/three-way %.3f"%(c['floor'],n_['floor'],np.round(c['crc0.1'],3),np.round(n_['crc0.1'],3),md))
finally:
    B=B_REAL
# (2) try to reproduce the VS Code numbers: raw folders, max_conf, autofocus counted positive
def raw_stats(fname):
    rr=list(csv.DictReader(open(B+"/runs/"+fname))); out={}
    for mic in ("Microscope-1","Microscope-2","Microscope-3"):
        p=[float(r['max_conf']) for r in rr if r['microscope']==mic and r['positive']=='1']
        n=[float(r['max_conf']) for r in rr if r['microscope']==mic and r['positive']=='0']
        out[mic]=(round(auroc(p,n),3),round(np.mean(np.array(n)>=0.25),2))
    p=[float(r['max_conf']) for r in rr if r['positive']=='1']; n=[float(r['max_conf']) for r in rr if r['positive']=='0']
    out['all']=round(auroc(p,n),3); return out
for f in ("scores_znsm_images.csv","scores_znsm_images_y11s1280_rectF.csv","scores_znsm_images_y11s1280_s1.csv","scores_znsm_images_y11s1280_s2.csv"):
    print(f,"(AUROC max-score, FA@0.25 negatives):",raw_stats(f))


# %% [cell 86]
print("VS Code baseline column check, rectF YOLO11n:",raw_stats("scores_znsm_images_rectF.csv"))
S=["y11s","y11s_s1","y11s_s2"]; vals={}
val=[json.load(open(B+f"/runs/{f}_summary.json")) for f in ("y11s1280","y11s1280_s1","y11s1280_s2")]
vals["mAP50 (val)"]=[v["test_mAP50"] for v in val]; vals["recall (val)"]=[v["test_recall"] for v in val]
vals["floor"]=[NEW[s]['floor'] for s in S]; vals["CRC a0.1 feasible"]=[NEW[s]['crc0.1'][1] for s in S]; vals["CRC a0.1 miss"]=[NEW[s]['crc0.1'][0] for s in S]
for mic in ("Microscope-2","Microscope-3"): vals[f"AUROC {mic}"]=[NEW[s][f'{mic}_auroc'] for s in S]
for mic in ("Microscope-1","Microscope-2","Microscope-3"):
    for a in (0.05,0.1): vals[f"src miss {mic} a{a}"]=[NEW[s][f'{mic}_src{a}'] for s in S]
for mic in ("Microscope-2","Microscope-3"):
    for a in (0.05,0.1):
        for q in ("miss","fp","refer_pos","refer_neg"): vals[f"3way {mic} a{a} {q}"]=[NEW[s][f'{mic}_sel{a}'][q] for s in S]
for mic in ("Microscope-1","Microscope-2","Microscope-3"):
    for a in (0.05,0.1): vals[f"tgt miss {mic} a{a}"]=[NEW[s][f'{mic}_tgt{a}'][0] for s in S]
rows=[]
for k,v in vals.items():
    v=np.array(v,float); rows.append([k]+[round(x,4) for x in v]+[round(v.mean(),4),round(v.std(ddof=1),4),round(v.min(),4),round(v.max(),4)]); print(k, np.round(v,3), "mean %.3f sd %.3f"%(v.mean(),v.std(ddof=1)))
with open(B+"/runs/seed_variation_y11s.csv","w",newline="") as fh:
    w=csv.writer(fh); w.writerow(["quantity","seed0","seed1","seed2","mean","sd","min","max"]); w.writerows(rows)


# %% [cell 87]
import glob, re, sklearn
print("sklearn", sklearn.__version__)
wd=os.environ.get("CS_WORKDIR","."); print(wd)
cands=[p for p in glob.glob(wd+"/**/*",recursive=True) if os.path.basename(p) in ("log.md","notebook.ipynb")]
print(cands[:5])
txt=""
for p in cands:
    if p.endswith("log.md"): txt+=open(p,errors="ignore").read()
print(len(txt))
for pat in [r"dhash|def dh", r"resize\(\(17|17, ?16|\(17,16\)", r"640.?480|640, ?480", r"n_estimators", r"Laplacian|laplace|FIND_EDGES|var\(\)", r"800.?600", r"most annotated|max\(.*n_b|sort.*n_bacilli", r"seed ?= ?42|random_state=42|default_rng\(42\)"]:
    ms=[m.start() for m in re.finditer(pat,txt)]
    print("==",pat,len(ms))
    for st in ms[:2]: print("   ...",txt[max(0,st-160):st+160].replace("\n"," | "))


# %% [cell 88]
import inspect, types
fns=[n for n,v in globals().items() if isinstance(v,types.FunctionType)]
print(sorted(fns))
for n in fns:
    if any(k in n.lower() for k in ("hash","feat","sharp","camera","dup","split")):
        try: print("=====",n); print(inspect.getsource(globals()[n])[:1500])
        except Exception as e: print("no source:",e)
print([n for n in globals() if any(k in n.lower() for k in ("hash","feat","sharp","cam"))])


# %% [cell 89]
from PIL import Image, ImageFilter
DS=B+"/dataset"
meta=list(csv.DictReader(open(DS+"/metadata.csv")))
print("metadata rows",len(meta),collections.Counter(r['Camera_System'] for r in meta),collections.Counter(r['Data_Split'] for r in meta))
nb=0
for p in glob.glob(DS+"/labels/*/*.txt"): nb+=sum(1 for l in open(p) if l.strip())
print("boxes in original labels:",nb, "label files:",len(glob.glob(DS+"/labels/*/*.txt")), "image files:",len(glob.glob(DS+"/images/*/*")))
# dHash as described: grey, resize to 17x16 (w x h), horizontal gradient sign -> 256 bits
mt=list(csv.DictReader(open(B+"/data_clean/master_table.csv"))); men=[r for r in mt if r['source']=='mendeley']
def dhash(p):
    a=np.asarray(Image.open(p).convert('L').resize((17,16),Image.BILINEAR),float); return (a[:,1:]>a[:,:-1]).flatten()
Hm=np.array([dhash(B+"/data_clean/"+r['path']) for r in men])
D=(Hm[:,None,:]!=Hm[None,:,:]).sum(2)
par=list(range(len(men)))
def fnd(x):
    while par[x]!=x: par[x]=par[par[x]]; x=par[x]
    return x
for i,j in zip(*np.where(np.triu(D<=40,1))): par[fnd(i)]=fnd(j)
grp=collections.Counter(fnd(i) for i in range(len(men))); big=[g for g,c in grp.items() if c>1]
print("re-run dHash: groups",len(big),"images in groups",sum(grp[g] for g in big))
stored=collections.Counter(r['dup_group'] for r in men if not r['dup_group'].startswith('u')); print("stored: groups",len(stored),"images",sum(stored.values()))
# same partition?
mine={}; 
for i in range(len(men)): mine.setdefault(fnd(i),set()).add(men[i]['image_id'])
st={}
for r in men:
    if not r['dup_group'].startswith('u'): st.setdefault(r['dup_group'],set()).add(r['image_id'])
print("identical partition:", sorted(map(sorted,[v for v in mine.values() if len(v)>1]))==sorted(map(sorted,st.values())))
same=np.array([[fnd(i)==fnd(j) for j in range(len(men))] for i in range(len(men))])
iu=np.triu_indices(len(men),1); print("unrelated-pair 1st percentile:",np.percentile(D[iu][~same[iu]],1))


# %% [cell 90]
imgsL={r['image_id']:Image.open(B+"/data_clean/"+r['path']).convert('L') for r in men}
def run_variant(filt,size=(17,16),axis="h"):
    Hs=[]
    for r in men:
        a=np.asarray(imgsL[r['image_id']].resize(size,filt),float)
        Hs.append(((a[:,1:]>a[:,:-1]) if axis=="h" else (a[1:,:]>a[:-1,:])).flatten())
    Hs=np.array(Hs); D_=(Hs[:,None,:]!=Hs[None,:,:]).sum(2)
    p=list(range(len(men)))
    def f(x):
        while p[x]!=x: p[x]=p[p[x]]; x=p[x]
        return x
    for i,j in zip(*np.where(np.triu(D_<=40,1))): p[f(i)]=f(j)
    groups={}
    for i in range(len(men)): groups.setdefault(f(i),set()).add(men[i]['image_id'])
    g=[frozenset(v) for v in groups.values() if len(v)>1]
    same=np.array([[f(i)==f(j) for j in range(len(men))] for i in range(len(men))]); iu=np.triu_indices(len(men),1)
    return len(g),sum(len(x) for x in g), set(g)==set(frozenset(v) for v in st.values()), np.percentile(D_[iu][~same[iu]],1)
for name,filt in (("NEAREST",Image.NEAREST),("BILINEAR",Image.BILINEAR),("BICUBIC",Image.BICUBIC),("LANCZOS",Image.LANCZOS),("BOX",Image.BOX)):
    print(name, run_variant(filt))


# %% [cell 91]
hs=np.load(B+"/runs/znsm_hash_sharp.npz",allow_pickle=True); files=[str(f) for f in hs['files']]; sharp=hs['sharp']
idx=[0,500,1500,2500,3400]
LAP=np.array([[0,1,0],[1,-4,1],[0,1,0]],float)
def lapvar(a):
    from numpy.lib.stride_tricks import sliding_window_view as sw
    w=sw(a,(3,3)); return float((w*LAP).sum((-1,-2)).var())
for i in idx:
    im=Image.open(ZR+"/"+files[i]).convert('L'); im8=im.resize((800,600))
    a=np.asarray(im8,float)
    print(files[i][:40], "stored %.3f"%sharp[i], "| FIND_EDGES var %.3f"%np.asarray(im8.filter(ImageFilter.FIND_EDGES),float).var(),
          "| Laplacian var %.3f"%lapvar(a), "| native size", im.size)


# %% [cell 92]
for i in (1500,2500):
    im=Image.open(ZR+"/"+files[i]).convert('L')
    out={}
    for nm,f in (("NEAREST",Image.NEAREST),("BILINEAR",Image.BILINEAR),("BICUBIC",Image.BICUBIC),("LANCZOS",Image.LANCZOS),("BOX",Image.BOX)):
        out["800x600 "+nm]=np.asarray(im.resize((800,600),f).filter(ImageFilter.FIND_EDGES),float).var()
    t=im.copy(); t.thumbnail((800,600)); out["thumbnail"+str(t.size)]=np.asarray(t.filter(ImageFilter.FIND_EDGES),float).var()
    t2=Image.open(ZR+"/"+files[i]); t2.draft('L',(800,600)); t2=t2.convert('L'); out["draft"+str(t2.size)]=np.asarray(t2.resize((800,600)).filter(ImageFilter.FIND_EDGES),float).var()
    print(files[i][:40],"stored %.3f"%sharp[i]); [print("   ",k,round(v,3)) for k,v in out.items()]


# %% [cell 93]
for i in (500,2500,3000):
    if "Microscope-3" not in files[i]: continue
    rgb=Image.open(ZR+"/"+files[i]).convert('RGB'); out={}
    for nm,f in (("BILINEAR",Image.BILINEAR),("BICUBIC",Image.BICUBIC),("LANCZOS",Image.LANCZOS),("BOX",Image.BOX)):
        out["RGB->resize "+nm+"->L"]=np.asarray(rgb.resize((800,600),f).convert('L').filter(ImageFilter.FIND_EDGES),float).var()
        out["L->resize "+nm+" reducing_gap=None"]=np.asarray(rgb.convert('L').resize((800,600),f,reducing_gap=None).filter(ImageFilter.FIND_EDGES),float).var()
    raw=Image.open(ZR+"/"+files[i]); 
    out["raw(no convert)->resize default->L"]=np.asarray(raw.resize((800,600)).convert('L').filter(ImageFilter.FIND_EDGES),float).var()
    try:
        import cv2; a=cv2.imread(ZR+"/"+files[i],0); out["cv2 INTER_AREA"]=np.asarray(Image.fromarray(cv2.resize(a,(800,600),interpolation=cv2.INTER_AREA)).filter(ImageFilter.FIND_EDGES),float).var()
    except Exception as e: out["cv2"]=str(e)[:30]
    print(files[i][:42],"stored %.3f"%sharp[i]); [print("   ",k, v if isinstance(v,str) else round(v,3)) for k,v in out.items()]


# %% [cell 94]
SH2={}
for f in files:
    im=Image.open(ZR+"/"+f).convert('L')
    if im.size!=(800,600): im=im.resize((800,600),Image.BILINEAR)
    SH2[f]=float(np.asarray(im.filter(ImageFilter.FIND_EDGES),float).var())
old=dict(zip(files,map(float,sharp)))
d=np.array([abs(SH2[f]-old[f])/max(old[f],1e-9) for f in files])
print("relative diff to stored: median %.4f, max %.4f, exact matches %d of %d"%(np.median(d),d.max(),int((d<1e-9).sum()),len(d)))
json.dump(SH2,open(CACHE+"/sharp_v2.json","w"))
rows={r['folder']+"/"+r['file']:r for r in csv.DictReader(open(B+"/runs/scores_znsm_images_y11s1280_rectF.csv"))}
for mic in ("Microscope-1","Microscope-2","Microscope-3"):
    seen=set(); rd=[]
    for k,r in sorted(rows.items()):
        if r['microscope']==mic and r['category']!='Autofocus' and H[k] not in BAD and H[k] not in seen: seen.add(H[k]); rd.append(k)
    af=[k for k,r in rows.items() if r['microscope']==mic and r['category']=='Autofocus']
    print(mic,"sharpness AUROC stored-method %.3f | explicit-method %.3f"%(auroc([old[k] for k in rd],[old[k] for k in af]),auroc([SH2[k] for k in rd],[SH2[k] for k in af])))


# %% [cell 95]
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
with open(B+"/runs/znsm_sharpness_v2.csv","w",newline="") as fh:
    w=csv.writer(fh); w.writerow(["file","sharpness_findedges_var_800x600_bilinear"]); w.writerows(sorted(SH2.items()))
def feats(p):
    im=Image.open(p).convert('RGB').resize((640,480),Image.BILINEAR)
    hsv=np.asarray(im.convert('HSV'),float); rgb=np.asarray(im,float); g=np.asarray(im.convert('L'),float)
    h=[np.histogram(hsv[...,c],bins=16,range=(0,256))[0]/hsv[...,c].size for c in range(3)]
    res=g-np.asarray(im.convert('L').filter(ImageFilter.BoxBlur(1)),float)
    return np.concatenate(h+[rgb.mean((0,1)),rgb.std((0,1)),[np.abs(res).mean(),res.std()]])
# Mendeley: one image per duplicate group, groups with conflicting camera labels dropped
grp=collections.defaultdict(list)
for r in men: grp[r['dup_group']].append(r)
keep=[v[0] for v in grp.values() if len({x['device'] for x in v})==1]
print("Mendeley images for camera test:",len(keep), "groups dropped:",sum(len({x['device'] for x in v})>1 for v in grp.values()))
X=np.array([feats(B+"/data_clean/"+r['path']) for r in keep]); y=np.array([r['device'] for r in keep]); print("features per image:",X.shape[1])
def evaluate_cam(X,y,label):
    cv=StratifiedKFold(5,shuffle=True,random_state=0); yp=np.random.default_rng(0).permutation(y)
    for nm,mdl in (("LR",make_pipeline(StandardScaler(),LogisticRegression(max_iter=5000))),("RF",RandomForestClassifier(400,random_state=0,n_jobs=-1))):
        a=cross_val_score(mdl,X,y,cv=cv,scoring="balanced_accuracy").mean(); b=cross_val_score(mdl,X,yp,cv=cv,scoring="balanced_accuracy").mean()
        print(f"  {label} {nm}: balanced accuracy {a:.3f} | permuted labels {b:.3f}")
evaluate_cam(X,y,"Mendeley camera")
# ZNSM control: one file per distinct content, autofocus excluded
seen=set(); zk=[]
for r in sorted(csv.DictReader(open(B+"/runs/scores_znsm_images.csv")),key=lambda r:r['folder']+r['file']):
    k=r['folder']+"/"+r['file']
    if r['category']!='Autofocus' and H[k] not in seen: seen.add(H[k]); zk.append((k,r['microscope']))
Xz=np.array([feats(ZR+"/"+k) for k,_ in zk]); yz=np.array([m for _,m in zk]); print("ZNSM images for control:",len(zk))
evaluate_cam(Xz,yz,"ZNSM microscope")


# %% [cell 96]
S1h={}
for r in csv.DictReader(open(B+"/runs/scores_znsm_images.csv")):
    k=r['folder']+"/"+r['file']; S1h[k]=hashlib.sha1(open(os.path.join(ZR,r['folder'],r['file']),'rb').read()).hexdigest()
for tagm,tagz,nm in (("_y11s1280_rectF","_y11s1280_rectF","y11s"),("_rectF","_rectF","y11n"),("_stainaug_rectF","_stainaug_rectF","stainaug"),("_y11s1280_s1","_y11s1280_s1","y11s_s1"),("_y11s1280_s2","_y11s1280_s2","y11s_s2")):
    bx=collections.defaultdict(list)
    for r in csv.DictReader(open(B+f"/runs/scores_mendeley_boxes{tagm}.csv")): bx[r['image_id']].append(float(r['conf']))
    s=np.sort([np.mean(sorted(bx[i],reverse=True)[:10]) if bx.get(i) else 0.0 for i in ids249])
    zr={r['folder']+"/"+r['file']:r for r in csv.DictReader(open(B+f"/runs/scores_znsm_images{tagz}.csv"))}
    labs=collections.defaultdict(set)
    for k,r in zr.items(): labs[S1h[k]].add(r['positive'])
    out=[]
    for a in (0.05,0.1):
        kk=int(a*250); t=np.partition(s,kk-1)[kk-1]
        for mic in ("Microscope-1","Microscope-2","Microscope-3"):
            P={}
            for k in sorted(zr):
                r=zr[k]
                if r['microscope']==mic and r['category']!='Autofocus' and r['positive']=='1' and len(labs[S1h[k]])==1: P.setdefault(S1h[k],topk(r))
            p=np.array(list(P.values())); out.append(abs(np.mean(p<t)-NEW[nm][f'{mic}_src{a}']))
    print(nm,"source-only miss: max |independent - main| = %.4f"%max(out))


# %% [cell 97]
doc_t5={("y11s",2,0.05):(4.7,4.8,29.2,43.4),("y11s",2,0.1):(9.6,9.0,11.3,16.4),("y11s",3,0.05):(4.7,4.7,17.7,65.6),("y11s",3,0.1):(9.5,8.6,8.1,32.2),
 ("y11n",2,0.05):(4.8,4.7,23.0,57.2),("y11n",2,0.1):(9.6,9.1,12.9,28.5),("y11n",3,0.05):(4.8,4.8,22.8,92.6),("y11n",3,0.1):(9.5,9.3,15.3,78.6),
 ("stainaug",2,0.05):(4.4,4.7,15.7,54.4),("stainaug",2,0.1):(9.5,8.4,7.7,21.2),("stainaug",3,0.05):(4.8,4.7,59.1,95.3),("stainaug",3,0.1):(9.5,9.6,49.2,90.4)}
bad_=[]
for (m,mic,a),v in doc_t5.items():
    s_=NEW[m][f"Microscope-{mic}_sel{a}"]; calc=tuple(round(100*s_[q],1) for q in ("miss","fp","refer_pos","refer_neg"))
    if calc!=v: bad_.append(("T5",m,mic,a,v,calc))
doc_t4={"y11s":(0.941,0.922,(0.17,0.24),(0.31,0.42),(0.27,0.37)),"y11n":(0.921,0.818,(0.32,0.45),(0.43,0.55),(0.30,0.53)),"stainaug":(0.944,0.531,(0.45,0.61),(0.39,0.49),(0.21,0.29))}
for m,v in doc_t4.items():
    d=NEW[m]; calc=(round(d['Microscope-2_auroc'],3),round(d['Microscope-3_auroc'],3))+tuple((round(d[f'Microscope-{i}_src0.05'],2),round(d[f'Microscope-{i}_src0.1'],2)) for i in (1,2,3))
    if calc!=v: bad_.append(("T4",m,v,calc))
doc_t3={"y11s":(8.6,0.194,1.0,0.096,0.68),"y11n":(9.0,0.194,1.0,0.098,0.56),"stainaug":(8.6,0.193,1.0,0.097,0.67)}
for m,v in doc_t3.items():
    d=NEW[m]; calc=(round(100*d['floor'],1),round(d['crc0.2'][0],3),round(d['crc0.2'][1],2),round(d['crc0.1'][0],3),round(d['crc0.1'][1],2))
    if calc!=v: bad_.append(("T3",m,v,calc))
# figure data vs NEW
for r in csv.DictReader(open(B+"/figures/fig1_data.csv")):
    d=NEW['y11s']; a=float(r['alpha']); mic=r['microscope']
    if abs(float(r['source_miss'])-d[f'{mic}_src{a}'])>1e-4 or abs(float(r['target_mean'])-d[f'{mic}_tgt{a}'][0])>1e-4: bad_.append(("fig2data",mic,a))
for r in csv.DictReader(open(B+"/figures/fig2_data.csv")):
    nm={"y11s1280":"y11s","baseline":"y11n","stainaug":"stainaug"}[r['model']]; s_=NEW[nm][f"{r['microscope']}_sel{float(r['alpha'])}"]
    if abs(float(r['refer_neg'])-s_['refer_neg'])>1e-4 or abs(float(r['miss'])-s_['miss'])>1e-4: bad_.append(("fig3data",r['model'],r['microscope'],r['alpha']))
print("mismatches:",bad_ if bad_ else "none")


# %% [cell 98]
from decimal import Decimal, ROUND_HALF_UP
for (m,mic,a) in [("y11s",3,0.1),("y11n",2,0.05),("y11n",3,0.05),("stainaug",2,0.1),("stainaug",3,0.1)]:
    s_=NEW[m][f"Microscope-{mic}_sel{a}"]
    print(m,mic,a,{q:(repr(100*float(s_[q])), str(Decimal(repr(100*float(s_[q]))).quantize(Decimal('0.1'),ROUND_HALF_UP))) for q in ("miss","fp","refer_pos","refer_neg")})


# %% [cell 99]
import os,glob
base="/mnt/user-data/folders/paper4"
print(os.path.exists(base))
print(sorted(os.listdir(base))[:60])
print(sorted(os.listdir(base+"/runs"))[:80])

# %% [cell 100]
import pandas as pd, json
R="/mnt/user-data/folders/paper4/runs/"
for f in ["scores_znsm_images_y11s1280_rectF.csv","scores_mendeley_boxes_y11s1280_rectF.csv","crc_test_only.csv","seed_variation_y11s.csv","znsm_removed_and_duplicates.csv","calsize_threeway.csv"]:
    d=pd.read_csv(R+f); print("==",f,d.shape); print(d.head(3).to_string()[:900])


# %% [cell 101]
import numpy as np
d=pd.read_csv(R+"seed_variation_y11s.csv")
pd.set_option("display.width",200)
print(d.to_string())
# recompute precise mean/sd for first rows from raw seed columns
for i,r in d.iterrows():
    v=np.array([r.seed0,r.seed1,r.seed2],float)
    if i<6 or 'miss' in str(r.quantity) or 'three' in str(r.quantity).lower(): print(r.quantity, repr(v.mean()), v.std(ddof=1), v.std(ddof=0))

# %% [cell 102]
for f in ["y11s1280_summary.json","y11s1280_s1_summary.json","y11s1280_s2_summary.json"]:
    print(f, open(R+f).read()[:700])
import subprocess
print(open("/mnt/user-data/folders/paper4/train_yolo11s_seeds.py").read()[:3000])

# %% [cell 103]
import re
for f in ["train_log_y11s1280.txt","train_log_y11s1280_part1.txt","train_log_y11s1280_s1.txt","train_log.txt","train_log_stainaug.txt"]:
    t=open(R+f,errors="ignore").read()
    print("==",f,len(t))
    for pat in [r"CUDA:.*",r"Ultralytics.*?(?:Python|torch).*",r"Python-[\d.]+.*",r"torch-[\d.+a-z]+.*",r"\d+ epochs completed in [\d.]+ hours.*",r"Speed:.*"]:
        m=re.findall(pat,t)
        if m: print("  ",pat[:20],"->",m[:2])

# %% [cell 104]
z=pd.read_csv(R+"znsm_removed_and_duplicates.csv")
print(z.status.value_counts()); print("distinct groups",z.content_group.nunique())
z['af']=z.category.str.startswith('Autofocus')
g=z.groupby('content_group').agg(n=('file','size'),af_any=('af','any'),af_all=('af','all'),labels=('label',lambda s:set(s)))
print("groups with autofocus and non-autofocus members:",(g.af_any&~g.af_all).sum())
print("distinct autofocus-only groups",(g.af_all).sum(), " distinct non-AF groups",(~g.af_any).sum())
conf=g[g.labels.apply(len)>1]; print("conflict groups",len(conf), "files",conf.n.sum())
print(z[z.af].label.value_counts())
print(z.groupby(['microscope','label','status']).size())

# %% [cell 105]
s=pd.read_csv(R+"scores_znsm_images_y11s1280_rectF.csv")
print(s.top50_conf.iloc[0][:200])
def top10(x):
    if not isinstance(x,str) or not x.strip(): return 0.0
    v=sorted([float(t) for t in x.replace(';',' ').replace(',',' ').split()],reverse=True)[:10]
    return float(np.mean(v)) if v else 0.0
s['score']=s.top50_conf.apply(top10)
key=s.folder+"/"+s.file.astype(str)
kept=set(z.loc[z.status=='kept','file'])
s['kept']=key.isin(kept)
c=s[s.kept & ~s.category.str.startswith('Autofocus')]
print(c.groupby(['microscope','positive']).size())
for m in ['Microscope-2','Microscope-3']:
    for lab in [0,1]:
        v=c[(c.microscope==m)&(c.positive==lab)].score.values
        print(m,lab,"n",len(v),"zeros",(v==0).sum(),"unique",len(np.unique(v)))

# %% [cell 106]
import json as _j
def top10(x):
    v=sorted(_j.loads(x),reverse=True)[:10] if isinstance(x,str) else []
    return float(np.mean(v)) if v else 0.0
s['score']=s.top50_conf.apply(top10)
s['kept']=(s.folder+"/"+s.file.astype(str)).isin(kept)
c=s[s.kept & ~s.category.str.startswith('Autofocus')]
print(c.groupby(['microscope','positive']).size())
for m in ['Microscope-2','Microscope-3']:
    for lab in [0,1]:
        v=c[(c.microscope==m)&(c.positive==lab)].score.values
        print(m,lab,"n",len(v),"zeros",(v==0).sum(),"unique",len(np.unique(v)))

# %% [cell 107]
kept=set(z.loc[z.status=='kept','file'])
s['kept']=(s.folder+"/"+s.file.astype(str)).isin(kept)
c=s[s.kept & ~s.category.str.startswith('Autofocus')]
print(c.groupby(['microscope','positive']).size())
for m in ['Microscope-2','Microscope-3']:
    for lab in [0,1]:
        v=c[(c.microscope==m)&(c.positive==lab)].score.values
        print(m,lab,"n",len(v),"zeros",(v==0).sum(),"unique",len(np.unique(v)))

# %% [cell 108]
import math
def threeway(pos,neg,a,b,m=20,draws=10000,seed=0):
    rng=np.random.default_rng(seed)
    klo=math.floor(a*(m+1)); khi=math.ceil((1-b)*(m+1))
    out={k:[] for k in ['miss','fp_ge','fp_gt','rp_ge','rp_gt','rn_ge','rn_gt','clamp','diff']}
    for _ in range(draws):
        ip=rng.permutation(len(pos)); ineg=rng.permutation(len(neg))
        cp,tp=np.sort(pos[ip[:m]]),pos[ip[m:]]; cn,tn=np.sort(neg[ineg[:m]]),neg[ineg[m:]]
        tlo=cp[klo-1] if klo>=1 else -np.inf
        thi=cn[khi-1]; clamp=thi<tlo; thi=max(thi,tlo)
        out['clamp'].append(clamp)
        out['miss'].append(np.mean(tp<tlo))
        for r,f in [('ge',lambda x:x>=thi),('gt',lambda x:x>thi)]:
            out['fp_'+r].append(np.mean(f(tn)))
            out['rp_'+r].append(np.mean((tp>=tlo)&~f(tp)))
            out['rn_'+r].append(np.mean((tn>=tlo)&~f(tn)))
        out['diff'].append(np.any((tn==thi))|np.any(tp==thi))
    return {k:np.mean(v) for k,v in out.items()}
for mic in ['Microscope-2','Microscope-3']:
    pos=c[(c.microscope==mic)&(c.positive==1)].score.values; neg=c[(c.microscope==mic)&(c.positive==0)].score.values
    for a in [0.05,0.10]:
        r=threeway(pos,neg,a,a); print(mic,a,{k:round(v,4) for k,v in r.items()})

# %% [cell 109]
def dist(pos,neg,a,m=20,draws=10000,seed=0):
    rng=np.random.default_rng(seed); klo=math.floor(a*(m+1)); khi=math.ceil((1-a)*(m+1))
    fp=[];rn=[];ms=[];rp=[]
    for _ in range(draws):
        ip=rng.permutation(len(pos)); ineg=rng.permutation(len(neg))
        cp,tp=np.sort(pos[ip[:m]]),pos[ip[m:]]; cn,tn=np.sort(neg[ineg[:m]]),neg[ineg[m:]]
        tlo=cp[klo-1]; thi=max(cn[khi-1],tlo)
        fp.append(np.mean(tn>thi)); rn.append(np.mean((tn>=tlo)&(tn<=thi))); ms.append(np.mean(tp<tlo)); rp.append(np.mean((tp>=tlo)&(tp<=thi)))
    q=lambda v:(np.round(np.percentile(v,[5,25,50,75,95]),3))
    return dict(fp=q(fp),fp_gt=np.mean(np.array(fp)>a),rn=q(rn),miss=q(ms),miss_gt=np.mean(np.array(ms)>a),rp=q(rp))
for mic in ['Microscope-2','Microscope-3']:
    pos=c[(c.microscope==mic)&(c.positive==1)].score.values; neg=c[(c.microscope==mic)&(c.positive==0)].score.values
    for a in [0.05,0.10]: print(mic,a,dist(pos,neg,a))

# %% [cell 110]
from sklearn.metrics import roc_auc_score
mb=pd.read_csv(R+"scores_mendeley_boxes_y11s1280_rectF.csv")
print(mb.columns.tolist(), mb.split.unique()[:5], mb.source.unique())
def topk(x,k):
    v=sorted(_j.loads(x),reverse=True)[:k] if isinstance(x,str) else []
    return float(np.mean(v)) if v else 0.0
res=[]
for k in [1,3,5,10,20]:
    sc=s.top50_conf.apply(lambda x:topk(x,k)); cc=sc[c.index]
    row={'k':k}
    for mic in ['Microscope-2','Microscope-3']:
        mm=(c.microscope==mic)
        row['AUROC_'+mic[-1]]=round(roc_auc_score(c.positive[mm],cc[mm]),3)
    res.append(row)
print(pd.DataFrame(res))

# %% [cell 111]
import glob as G
def img_scores(df):
    return df.groupby(['split','image_id']).conf.apply(lambda v: float(np.mean(sorted(v,reverse=True)[:10])))
out=[]
for tag,zf in [("y11s","y11s1280_rectF"),("y11s_s1","y11s1280_s1"),("y11s_s2","y11s1280_s2"),("y11n","rectF"),("stain","stainaug_rectF")]:
    mbx=pd.read_csv(R+f"scores_mendeley_boxes_{zf}.csv") if tag not in("y11n",) else pd.read_csv(R+"scores_mendeley_boxes_rectF.csv")
    sc=img_scores(mbx)
    zs=pd.read_csv(R+f"scores_znsm_images_{zf}.csv"); zs['score']=zs.top50_conf.apply(lambda x:topk(x,10))
    zs['kept']=(zs.folder+"/"+zs.file.astype(str)).isin(kept); zc=zs[zs.kept&~zs.category.str.startswith('Autofocus')&(zs.positive==1)]
    for pool,v in [("pooled",sc.values),("test",sc.xs('test',level='split').values),("val",sc.xs('val',level='split').values)]:
        for a in [0.05,0.10]:
            k=math.floor(a*(len(v)+1)); t=np.sort(v)[k-1]
            miss=[round(np.mean(zc[zc.microscope==m].score.values<t),3) for m in ['Microscope-1','Microscope-2','Microscope-3']]
            out.append((tag,pool,len(v),a,round(t,4),miss))
for o in out: print(o)

# %% [cell 112]
import os
base="/mnt/user-data/folders/paper4/data_clean/yolo_mendeley"
print(os.listdir(base))
pos_ids={}
for sp in ['val','test']:
    for d in [f"{base}/labels/{sp}",f"{base}/{sp}/labels"]:
        if os.path.isdir(d):
            ids=[f[:-4] for f in os.listdir(d) if f.endswith('.txt') and os.path.getsize(os.path.join(d,f))>0]
            pos_ids[sp]=set(ids); print(sp,d,len(os.listdir(d)),len(ids))

# %% [cell 113]
out=[]
for tag,mf,zf in [("y11s","y11s1280_rectF","y11s1280_rectF"),("y11s_s1","y11s1280_s1","y11s1280_s1"),("y11s_s2","y11s1280_s2","y11s1280_s2"),("y11n","rectF","rectF"),("stain","stainaug_rectF","stainaug_rectF")]:
    mbx=pd.read_csv(R+f"scores_mendeley_boxes_{mf}.csv"); sc=img_scores(mbx)
    get=lambda sp: np.array([sc.get((sp,i),0.0) for i in sorted(pos_ids[sp])])
    zs=pd.read_csv(R+f"scores_znsm_images_{zf}.csv"); zs['score']=zs.top50_conf.apply(lambda x:topk(x,10))
    zs['kept']=(zs.folder+"/"+zs.file.astype(str)).isin(kept); zc=zs[zs.kept&~zs.category.str.startswith('Autofocus')&(zs.positive==1)]
    for pool,v in [("pooled",np.r_[get('val'),get('test')]),("test",get('test'))]:
        for a in [0.05,0.10]:
            k=math.floor(a*(len(v)+1)); t=np.sort(v)[k-1]
            miss=[round(float(np.mean(zc[zc.microscope==m].score.values<t)),3) for m in ['Microscope-1','Microscope-2','Microscope-3']]
            out.append((tag,pool,len(v),a,k,round(float(t),4),miss))
for o in out: print(o)

# %% [cell 114]
j=_j.load(open(R+"clean_results_rectF.json"))
print(type(j), list(j)[:10] if isinstance(j,dict) else len(j))
print(_j.dumps(j)[:2500])

# %% [cell 115]
print(open("/mnt/user-data/folders/paper4/train_yolo11s_seeds.py").read()[3000:])

# %% [cell 116]
import os
P="/mnt/user-data/folders/paper4/"
for w in ["runs/baseline_yolo11n/weights/best.pt","runs/stainaug_yolo11n/weights/best.pt","runs/y11s1280/weights/best.pt","runs/y11s1280_s1/weights/best.pt","runs/y11s1280_s2/weights/best.pt"]:
    print(w, os.path.exists(P+w))
Z=P+"dataset/ZNSMiDB (2)"
print(os.path.exists(Z)); print(sorted(os.listdir(Z))[:40])
print(open(P+"train_baseline.py").read()[:1500])

# %% [cell 117]
from PIL import Image, ImageFilter
import numpy as np, pandas as pd, os, time
Z="/mnt/user-data/folders/paper4/dataset/ZNSMiDB (2)/"
kk=z[(z.status=='kept')&(~z.category.str.startswith('Autofocus'))].copy()
kk['folder']=kk.file.str.split('/').str[0]
def feats(path):
    im=Image.open(path).convert('RGB').resize((640,480),Image.BILINEAR)
    a=np.asarray(im,float)
    hsv=np.asarray(im.convert('HSV'))
    h=[np.histogram(hsv[...,c],bins=16,range=(0,256))[0]/hsv[...,c].size for c in range(3)]
    g=np.asarray(im.convert('L'),float)
    blur=np.asarray(im.convert('L').filter(ImageFilter.BoxBlur(1)),float)
    r=g-blur
    return np.r_[np.concatenate(h),a.reshape(-1,3).mean(0),a.reshape(-1,3).std(0),np.abs(r).mean(),r.std()]
t=time.time(); F=[]
for f in kk.file: F.append(feats(Z+f))
kk_F=np.array(F); print(kk_F.shape, round(time.time()-t,1),"s")
np.save(R+"../folder_features.npy",kk_F); kk.to_csv(R+"../folder_features_index.csv",index=False)

# %% [cell 118]
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
import itertools, warnings; warnings.filterwarnings("ignore")
kk=kk.reset_index(drop=True); X=kk_F
print(kk.groupby(['microscope','folder','label']).size().to_string())
def sep(ia,ib,perm=False,seed=0):
    Xp=np.r_[X[ia],X[ib]]; y=np.r_[np.zeros(len(ia)),np.ones(len(ib))]
    if perm: y=np.random.default_rng(seed).permutation(y)
    clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000))
    return cross_val_score(clf,Xp,y,cv=StratifiedKFold(5,shuffle=True,random_state=0),scoring='balanced_accuracy').mean()
res=[]
for mic in ['Microscope-1','Microscope-2','Microscope-3']:
    d=kk[kk.microscope==mic]; fol=[f for f,n in d.folder.value_counts().items() if n>=10]
    for a,b in itertools.combinations(fol,2):
        ia=d.index[d.folder==a].values; ib=d.index[d.folder==b].values
        kind='neg-pos' if 'Without' in a or 'Without' in b else 'pos-pos'
        res.append(dict(mic=mic,a=a,b=b,kind=kind,na=len(ia),nb=len(ib),bacc=sep(ia,ib),perm=sep(ia,ib,True)))
res=pd.DataFrame(res); res.to_csv(R+"../exp1_folder_pairs.csv",index=False)
print(res.groupby(['mic','kind']).agg(n=('bacc','size'),median=('bacc','median'),min=('bacc','min'),max=('bacc','max'),perm_med=('perm','median')).round(3))

# %% [cell 119]
sc=s.assign(key=s.folder+"/"+s.file.astype(str)).set_index('key').score
kk['score']=sc.reindex(kk.file).values
rows=[]
for mic in ['Microscope-2','Microscope-3']:
    d=kk[kk.microscope==mic]; neg=d[d.label=='negative'].score.values
    pos=d[d.label=='positive']
    # eta^2 of folder among positives
    gm=pos.score.mean(); ssb=sum(len(g)*(g.score.mean()-gm)**2 for _,g in pos.groupby('folder')); sst=((pos.score-gm)**2).sum()
    for f,g in pos.groupby('folder'):
        rows.append(dict(mic=mic,folder=f,n=len(g),median_score=round(g.score.median(),3),auroc_vs_neg=round(roc_auc_score(np.r_[np.zeros(len(neg)),np.ones(len(g))],np.r_[neg,g.score.values]),3)))
    print(mic,"eta2 folder among positives:",round(ssb/sst,3),"neg median score",round(np.median(neg),3))
r=pd.DataFrame(rows); print(r.to_string()); r.to_csv(R+"../exp1_auroc_by_folder.csv",index=False)

# %% [cell 120]
rng=np.random.default_rng(0)
out=[]
for mic in ['Microscope-1','Microscope-2','Microscope-3']:
    pos=kk[(kk.microscope==mic)&(kk.label=='positive')]
    for a in [0.05,0.10]:
        k=math.floor(a*21); per=[]
        for f,g in pos.groupby('folder'):
            other=pos[pos.folder!=f].score.values; test=g.score.values
            m=[np.mean(test<np.sort(rng.choice(other,20,replace=False))[k-1]) for _ in range(2000)]
            per.append((f,len(g),np.mean(m)))
        w=np.array([p[1] for p in per]); mm=np.array([p[2] for p in per])
        out.append(dict(mic=mic,alpha=a,miss_grouped=round(float((w*mm).sum()/w.sum()),3),worst_folder=round(float(mm.max()),3),
                        folders_over_target=int((mm>a).sum()),n_folders=len(per)))
print(pd.DataFrame(out).to_string())

# %% [cell 121]
import shutil
outd="/mnt/user-data/folders/paper4/review_blind"
os.makedirs(outd+"/images",exist_ok=True)
rng=np.random.default_rng(42); sel=[]
for mic in ['Microscope-1','Microscope-2','Microscope-3']:
    neg=kk[(kk.microscope==mic)&(kk.label=='negative')]
    pos=kk[(kk.microscope==mic)&(kk.label=='positive')]
    sel.append(neg); sel.append(pos.iloc[rng.choice(len(pos),len(neg),replace=False)])
sel=pd.concat(sel).sample(frac=1,random_state=7).reset_index(drop=True)
sel['review_id']=[f"R{i+1:03d}" for i in range(len(sel))]
for _,r in sel.iterrows():
    ext=os.path.splitext(r.file)[1]
    shutil.copy2(Z+r.file, f"{outd}/images/{r.review_id}{ext}")
sel[['review_id','file','microscope','label']].to_csv(outd+"/KEY_do_not_open_until_review_done.csv",index=False)
form=pd.DataFrame({'review_id':sel.review_id,'bacilli_seen (yes/no/unsure)':'','image_readable (yes/no)':'','comment':''})
form.to_csv(outd+"/review_form.csv",index=False,encoding='utf-8-sig')
print(len(sel), sel.groupby(['microscope','label']).size().to_dict()); print(os.listdir(outd)[:5], len(os.listdir(outd+"/images")))

# %% [cell 122]
from PIL import Image
def meta(p):
    im=Image.open(p); ex=im.getexif(); return im.size[0],im.size[1],ex.get(274,1)
M=[meta(Z+f) for f in kk.file]
kk['W']=[m[0] for m in M]; kk['H']=[m[1] for m in M]; kk['ori']=[m[2] for m in M]
kk['grp']=kk.W.astype(str)+"x"+kk.H.astype(str)+"_o"+kk.ori.astype(str)
print(kk.groupby(['microscope','grp','label']).size().to_string())

# %% [cell 123]
G={'Microscope-2':'1280x1024_o1','Microscope-3':'3984x2988_o6'}
for mic,g in G.items():
    d=kk[(kk.microscope==mic)&(kk.grp==g)]
    neg=d[d.label=='negative'].score.values; pos=d[d.label=='positive']
    allpos=kk[(kk.microscope==mic)&(kk.label=='positive')].score.values
    allneg=kk[(kk.microscope==mic)&(kk.label=='negative')].score.values
    au=lambda n,p: roc_auc_score(np.r_[np.zeros(len(n)),np.ones(len(p))],np.r_[n,p])
    print(mic,g,"neg",len(neg),"pos",len(pos),"AUROC same group",round(au(neg,pos.score.values),3),"| all",round(au(allneg,allpos),3),
          "| other groups pos vs neg",round(au(neg,kk[(kk.microscope==mic)&(kk.label=='positive')&(kk.grp!=g)].score.values),3))
    print("  folders in group:",pos.folder.value_counts().to_dict())
    gm=pos.score.mean(); print("  eta2 within group:",round(sum(len(x)*(x.score.mean()-gm)**2 for _,x in pos.groupby('folder'))/((pos.score-gm)**2).sum(),3))
    sub=res[(res.mic==mic)]
    fol=set(d.folder)
    sub=sub[sub.a.isin(fol)&sub.b.isin(fol)]
    print(sub.groupby('kind').bacc.agg(['size','median','min','max']).round(3))

# %% [cell 124]
E=R+"exp3/"
print(os.listdir(E)[:20])
bx={t:pd.read_csv(E+f"boxes_znsm_{t}.csv") for t in ['y11n','stainaug','y11s']}
b=bx['y11n']; print(b.head(2).to_string()); print(b.groupby(['microscope','img_w','img_h']).size())

# %% [cell 125]
kk['key']=kk.file
def analyse(tag, share=0.10, cell=0.02, minconf=0.01, mic='Microscope-3'):
    b=bx[tag].copy(); b['key']=b.folder+"/"+b.file
    b=b[b.key.isin(set(kk.key))&(b.microscope==mic)]
    b['g']=b.img_w.astype(str)+"x"+b.img_h.astype(str)
    b['cxi']=(b.cx/cell).astype(int); b['cyi']=(b.cy/cell).astype(int)
    nimg=b.groupby('g').key.nunique()  # images with >=1 box; denominator uses all kept images per group below
    flagged=set()
    for g,d in b[b.conf>=minconf].groupby('g'):
        ng=d.key.nunique()
        cnt=d.groupby(['cxi','cyi']).key.nunique()
        for (x,y),n in cnt.items():
            if n/ng>share: flagged|={(g,x+dx,y+dy) for dx in (-1,0,1) for dy in (-1,0,1)}
    keep=~pd.Series([(g,x,y) in flagged for g,x,y in zip(b.g,b.cxi,b.cyi)],index=b.index)
    def scores(bb):
        s10=bb.groupby('key').conf.apply(lambda v: np.mean(sorted(v,reverse=True)[:10])); mx=bb.groupby('key').conf.max()
        d=kk[kk.microscope==mic][['key','label']].copy()
        d['s10']=d.key.map(s10).fillna(0); d['mx']=d.key.map(mx).fillna(0); return d
    out={}
    for name,bb in [('all',b),('masked',b[keep])]:
        d=scores(bb); y=(d.label=='positive').astype(int)
        out[name]=(round(roc_auc_score(y,d.s10),3),round(roc_auc_score(y,d.mx),3))
    cells=sorted({(g,x,y) for g,x,y in flagged if (g,x,y) in set(zip(b.g,b.cxi,b.cyi))})
    return out, len(flagged)//9, (~keep).sum(), len(b)
for t in ['y11n','stainaug','y11s']:
    print(t, analyse(t))

# %% [cell 126]
for sh in [0.05,0.2,0.3]:
    print(sh,{t:analyse(t,share=sh)[0]['masked'] for t in ['y11n','stainaug','y11s']})
# also M2 as control with default share
print("M2",{t:analyse(t,mic='Microscope-2') [0] for t in ['y11n','stainaug','y11s']})

# %% [cell 127]
for t in ['y11n','y11s']:
    b=bx[t].copy(); b['key']=b.folder+"/"+b.file
    b=b[b.key.isin(set(kk.key))&(b.microscope=='Microscope-3')&(b.img_w==2988)&(b.img_h==3984)]
    lab=b.drop_duplicates('key').set_index('key').positive
    for (x,y) in [(0.47,0.44),(0.55,0.30)]:
        near=b[(abs(b.cx-x)<0.02)&(abs(b.cy-y)<0.02)]
        imgs=near.key.unique()
        print(t,(x,y),"images with box:",len(imgs),"of",b.key.nunique(),"| neg:",int((lab[imgs]==0).sum()),"pos:",int((lab[imgs]==1).sum()),
              "| median conf neg",round(near[near.positive==0].groupby('key').conf.max().median(),3),"pos",round(near[near.positive==1].groupby('key').conf.max().median(),3))

# %% [cell 128]
for t in ['y11n','stainaug','y11s']:
    b=bx[t].copy(); b['key']=b.folder+"/"+b.file
    n=b[b.key.isin(set(kk.key))&(b.microscope=='Microscope-3')&(b.positive==0)]
    top=n.loc[n.groupby('key').conf.idxmax()]
    a=((abs(top.cx-0.47)<0.03)&(abs(top.cy-0.44)<0.03)).sum(); d=((abs(top.cx-0.55)<0.03)&(abs(top.cy-0.30)<0.03)).sum()
    print(t,"neg images with boxes",len(top),"top at artefact",a,"top at black spot",d, "top conf>=0.25 at artefact",((abs(top.cx-0.47)<0.03)&(abs(top.cy-0.44)<0.03)&(top.conf>=0.25)).sum())

# %% [cell 129]
rows=[]
for sh in [0.05,0.10,0.2,0.3]:
    for t in ['y11n','stainaug','y11s']:
        o=analyse(t,share=sh)[0]
        rows.append(dict(threshold=sh,model=t,auroc_top10_all=o['all'][0],auroc_max_all=o['all'][1],auroc_top10_masked=o['masked'][0],auroc_max_masked=o['masked'][1]))
pd.DataFrame(rows).to_csv(E+"exp3_masking_auroc_M3.csv",index=False); print(pd.DataFrame(rows).to_string())

# %% [cell 130]
import os, json, math, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
R="/mnt/user-data/folders/paper4/runs/"
print([f for f in os.listdir(R) if 'y11n1280' in f])
print('kk' in globals(), 'pos_ids' in globals())

# %% [cell 131]
import os, json, math, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
R="/mnt/user-data/folders/paper4/runs/"; base="/mnt/user-data/folders/paper4/data_clean/yolo_mendeley"
z=pd.read_csv(R+"znsm_removed_and_duplicates.csv")
kept=set(z.loc[z.status=='kept','file'])
pos_ids={sp:{f[:-4] for f in os.listdir(f"{base}/labels/{sp}") if f.endswith('.txt') and os.path.getsize(f"{base}/labels/{sp}/{f}")>0} for sp in ['val','test']}
def topk(x,k=10):
    v=sorted(json.loads(x),reverse=True)[:k] if isinstance(x,str) else []
    return float(np.mean(v)) if v else 0.0
def threeway(pos,neg,a,m=20,draws=10000,seed=0):
    rng=np.random.default_rng(seed); klo=math.floor(a*(m+1)); khi=math.ceil((1-a)*(m+1)); o=np.zeros(4)
    for _ in range(draws):
        ip=rng.permutation(len(pos)); ineg=rng.permutation(len(neg))
        cp,tp=np.sort(pos[ip[:m]]),pos[ip[m:]]; cn,tn=np.sort(neg[ineg[:m]]),neg[ineg[m:]]
        tlo=cp[klo-1]; thi=max(cn[khi-1],tlo)
        o+=[np.mean(tp<tlo),np.mean(tn>thi),np.mean((tp>=tlo)&(tp<=thi)),np.mean((tn>=tlo)&(tn<=thi))]
    return o/draws
models={"y11s_s0":("y11s1280_rectF","y11s1280_rectF","y11s1280"),"y11s_s1":("y11s1280_s1","y11s1280_s1","y11s1280_s1"),"y11s_s2":("y11s1280_s2","y11s1280_s2","y11s1280_s2"),
        "y11n1280_s0":("y11n1280_s0","y11n1280_s0","y11n1280_s0"),"y11n1280_s1":("y11n1280_s1","y11n1280_s1","y11n1280_s1"),"y11n1280_s2":("y11n1280_s2","y11n1280_s2","y11n1280_s2")}
rows=[]
for tag,(mf,zf,sumf) in models.items():
    summ=json.load(open(R+f"{sumf}_summary.json"))
    mb=pd.read_csv(R+f"scores_mendeley_boxes_{mf}.csv")
    sc=mb.groupby(['split','image_id']).conf.apply(lambda v: float(np.mean(sorted(v,reverse=True)[:10])))
    src=np.array([sc.get((sp,i),0.0) for sp in ['val','test'] for i in sorted(pos_ids[sp])])
    zs=pd.read_csv(R+f"scores_znsm_images_{zf}.csv"); assert len(zs)==3519
    zs['score']=zs.top50_conf.apply(topk)
    c=zs[(zs.folder+"/"+zs.file.astype(str)).isin(kept)&~zs.category.str.startswith('Autofocus')]
    r=dict(model=tag,mAP50=summ['test_mAP50'])
    for mic in ['Microscope-1','Microscope-2','Microscope-3']:
        d=c[c.microscope==mic]; p=d[d.positive==1]
        t05=np.sort(src)[math.floor(0.05*(len(src)+1))-1]
        r[f'src05_{mic[-1]}']=np.mean(p.score<t05)
        if mic!='Microscope-1':
            n=d[d.positive==0]
            r[f'auc_{mic[-1]}']=roc_auc_score(d.positive,d.score); r[f'aucmax_{mic[-1]}']=roc_auc_score(d.positive,d.max_conf)
            r[f'fa025_{mic[-1]}']=np.mean(n.max_conf>=0.25)
            for a in [0.05,0.10]:
                mi,fp,rp,rn=threeway(p.score.values,n.score.values,a)
                r[f'miss{a}_{mic[-1]}']=mi; r[f'fp{a}_{mic[-1]}']=fp; r[f'rneg{a}_{mic[-1]}']=rn; r[f'rpos{a}_{mic[-1]}']=rp
    rows.append(r)
T=pd.DataFrame(rows).set_index('model'); T.to_csv(R+"exp4_controlled_comparison.csv")
pd.set_option('display.width',250); print(T.T.round(3).to_string())

# %% [cell 132]
out=[]
for tag in ["y11n1280_s0","y11n1280_s1","y11n1280_s2"]:
    mb=pd.read_csv(R+f"scores_mendeley_boxes_{tag}.csv")
    sc=mb.groupby(['split','image_id']).conf.apply(lambda v: float(np.mean(sorted(v,reverse=True)[:10])))
    zs=pd.read_csv(R+f"scores_znsm_images_{tag}.csv"); zs['score']=zs.top50_conf.apply(topk)
    c=zs[(zs.folder+"/"+zs.file.astype(str)).isin(kept)&~zs.category.str.startswith('Autofocus')&(zs.positive==1)]
    for pool,v in [("pooled",np.array([sc.get((sp,i),0.0) for sp in ['val','test'] for i in sorted(pos_ids[sp])])),("test",np.array([sc.get(('test',i),0.0) for i in sorted(pos_ids['test'])]))]:
        t=np.sort(v)[math.floor(0.05*(len(v)+1))-1]
        out.append((tag,pool,[round(float(np.mean(c[c.microscope==m].score<t)),3) for m in ['Microscope-1','Microscope-2','Microscope-3']]))
for o in out: print(o)
