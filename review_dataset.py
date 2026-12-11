#!/usr/bin/env python3
"""Touchpad-friendly local web UI for manually filtering fused YOLO images."""

from __future__ import annotations

import argparse
import json
import mimetypes
import shutil
import subprocess
import sys
import threading
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import cv2
import numpy as np

from verify_dataset import IMAGE_EXTENSIONS, parse_label


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "output" / "drone_poisson_15000"


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>融合数据人工筛选</title>
<style>
:root{color-scheme:dark;--bg:#11151b;--panel:#1a2029;--line:#344051;--text:#eef3f8;
--muted:#9eacbd;--keep:#2ecc71;--reject:#ff5d67;--accent:#5ca9ff;--warn:#ffca4b}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font-family:-apple-system,
BlinkMacSystemFont,"Segoe UI","PingFang SC",sans-serif;height:100vh;overflow:hidden}
header{height:70px;background:var(--panel);border-bottom:1px solid var(--line);display:flex;
align-items:center;gap:18px;padding:10px 20px}h1{font-size:20px;margin:0;white-space:nowrap}
.stats{display:flex;gap:13px;flex-wrap:wrap;font-size:14px}.stat b{font-size:17px}.keep{color:var(--keep)}
.reject{color:var(--reject)}.muted{color:var(--muted)}.spacer{flex:1}
select,input,button{font:inherit;color:var(--text);background:#252d39;border:1px solid var(--line);
border-radius:9px;padding:9px 12px}input{width:92px}button{cursor:pointer;font-weight:650}
button:hover{filter:brightness(1.18)}button:disabled{opacity:.4;cursor:default}
main{height:calc(100vh - 145px);display:grid;grid-template-columns:minmax(0,1fr) 310px;gap:14px;padding:14px}
.viewer{min-width:0;display:flex;align-items:center;justify-content:center;background:#0a0d11;
border:3px solid var(--line);border-radius:14px;overflow:hidden;position:relative}
.viewer[data-decision="keep"]{border-color:var(--keep)}.viewer[data-decision="reject"]{border-color:var(--reject)}
.image-wrap{position:relative;max-height:100%;max-width:100%;aspect-ratio:1/1}
#image{display:block;max-height:100%;max-width:100%;width:auto;height:auto;object-fit:contain}
#boxes{position:absolute;inset:0;width:100%;height:100%;pointer-events:auto}
.side{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:18px;
display:flex;flex-direction:column;gap:15px}.name{font:600 17px ui-monospace,SFMono-Regular,Menlo,monospace;
word-break:break-all}.pill{display:inline-block;padding:5px 9px;border-radius:999px;background:#293241;font-size:13px}
.help{font-size:14px;line-height:1.75;color:var(--muted)}.help kbd{color:var(--text);background:#303a49;
border:1px solid #4a576a;border-radius:5px;padding:1px 6px}.toggle{display:flex;align-items:center;gap:8px}
.toggle input{width:auto}.notice{font-size:13px;color:var(--warn);line-height:1.5}
.object-actions{display:grid;grid-template-columns:1fr 1fr;gap:8px}.object-actions button{padding:10px 7px}
footer{height:75px;background:var(--panel);border-top:1px solid var(--line);display:flex;align-items:center;
justify-content:center;gap:12px;padding:10px}.action{min-width:135px;font-size:17px;padding:12px 18px}
.keep-btn{background:#17663a;border-color:var(--keep)}.reject-btn{background:#761f28;border-color:var(--reject)}
.apply-btn{background:#625018;border-color:var(--warn)}#message{position:fixed;left:50%;bottom:88px;
transform:translateX(-50%);background:#080a0d;border:1px solid var(--line);padding:10px 16px;border-radius:9px;
opacity:0;pointer-events:none;transition:.2s;z-index:10}#message.show{opacity:1}
@media(max-width:900px){main{grid-template-columns:1fr}.side{display:none}header{gap:8px;padding:8px 10px}
.stats .optional{display:none}.action{min-width:92px;padding:11px 8px}footer{gap:6px}}
</style>
</head>
<body>
<header>
  <h1>融合数据人工筛选</h1>
  <div class="stats">
    <span class="stat">总数 <b id="total">0</b></span>
    <span class="stat keep">保留 <b id="kept">0</b></span>
    <span class="stat reject">剔除 <b id="rejected">0</b></span>
    <span class="stat muted optional">未检查 <b id="unreviewed">0</b></span>
    <span class="stat optional">有效文件 <b id="active">0</b></span>
  </div>
  <div class="spacer"></div>
  <select id="filter" title="筛选显示范围">
    <option value="unreviewed">只看未检查</option>
    <option value="all">查看全部</option>
    <option value="keep">只看保留</option>
    <option value="reject">只看剔除</option>
  </select>
  <input id="jump" type="number" min="1" placeholder="跳到序号">
</header>
<main>
  <section id="viewer" class="viewer" data-decision="unreviewed">
    <div class="image-wrap"><img id="image" alt="dataset image"><svg id="boxes" viewBox="0 0 640 640"></svg></div>
  </section>
  <aside class="side">
    <div><div class="muted">当前图片</div><div id="name" class="name">加载中…</div></div>
    <div><span id="position" class="pill">0 / 0</span> <span id="decision" class="pill">未检查</span></div>
    <div>有效目标：<b id="objects">0</b>　已局部删除：<b id="removedObjects">0</b></div>
    <div>选中目标：<b id="selectedObject">未选择</b></div>
    <div class="object-actions">
      <button id="removeObject" class="reject-btn">删除选中目标 R</button>
      <button id="restoreObject">恢复选中目标 T</button>
    </div>
    <label class="toggle"><input id="showBoxes" type="checkbox" checked>显示YOLO标签框</label>
    <div class="notice">局部删除：先点击黄色目标框，再删除选中目标；程序会用对应原始背景恢复该区域并删除该条标签。整张剔除仍需点击底部“应用筛选”。</div>
    <div class="help">
      <b>快捷键</b><br>
      <kbd>K</kbd> / <kbd>Enter</kbd> 保留<br>
      <kbd>X</kbd> / <kbd>Delete</kbd> 剔除<br>
      <kbd>R</kbd> 删除选中的单个目标<br>
      <kbd>T</kbd> 恢复选中的单个目标<br>
      <kbd>A</kbd> / <kbd>←</kbd> 上一张<br>
      <kbd>D</kbd> / <kbd>→</kbd> 下一张<br>
      <kbd>U</kbd> 撤销上一次决定<br>
      <kbd>B</kbd> 显示/隐藏标签框
    </div>
  </aside>
</main>
<footer>
  <button id="prev" class="action">← 上一张</button>
  <button id="keep" class="action keep-btn">✓ 保留 K</button>
  <button id="reject" class="action reject-btn">✕ 剔除 X</button>
  <button id="undo" class="action">↶ 撤销 U</button>
  <button id="next" class="action">下一张 →</button>
  <button id="apply" class="action apply-btn">应用筛选</button>
</footer>
<div id="message"></div>
<script>
let items=[], currentName=null, history=[], selectedObjectId=null;
const $=id=>document.getElementById(id);
function visible(){const f=$('filter').value;return items.filter(x=>f==='all'||x.decision===f)}
function current(){return items.find(x=>x.name===currentName)}
function counts(){
  $('total').textContent=items.length;
  $('kept').textContent=items.filter(x=>x.decision==='keep').length;
  $('rejected').textContent=items.filter(x=>x.decision==='reject').length;
  $('unreviewed').textContent=items.filter(x=>x.decision==='unreviewed').length;
  $('active').textContent=items.filter(x=>x.active).length;
}
function toast(text){const el=$('message');el.textContent=text;el.classList.add('show');setTimeout(()=>el.classList.remove('show'),1800)}
function chooseFallback(anchor=0){const list=visible();if(!list.length){currentName=null;render();return}
  const after=list.find(x=>x.order>=anchor);currentName=(after||list[0]).name;selectedObjectId=null;render();saveCursor()}
function render(){counts();const list=visible();let item=current();
  if(!item||!list.some(x=>x.name===item.name)){chooseFallback(item?item.order:0);return}
  const pos=list.findIndex(x=>x.name===item.name);$('position').textContent=`${pos+1} / ${list.length}`;
  const activeBoxes=item.boxes.filter(x=>!x.removed);const removedBoxes=item.boxes.filter(x=>x.removed);
  $('name').textContent=item.name+'.jpg';$('objects').textContent=activeBoxes.length;$('removedObjects').textContent=removedBoxes.length;
  const selected=item.boxes.find(x=>x.id===selectedObjectId);$('selectedObject').textContent=selected?`#${selected.id+1}${selected.removed?'（已删除）':''}`:'未选择';
  $('removeObject').disabled=!selected||selected.removed;$('restoreObject').disabled=!selected||!selected.removed;
  const labels={keep:'已保留',reject:'已剔除',unreviewed:'未检查'};$('decision').textContent=labels[item.decision];
  $('decision').className='pill '+(item.decision==='keep'?'keep':item.decision==='reject'?'reject':'');
  $('viewer').dataset.decision=item.decision;$('image').src=`/image/${encodeURIComponent(item.name)}?v=${item.image_version}`;
  const svg=$('boxes');svg.innerHTML='';
  if($('showBoxes').checked){for(const entry of item.boxes){const b=entry.values;const r=document.createElementNS('http://www.w3.org/2000/svg','rect');
    r.setAttribute('x',(b[1]-b[3]/2)*640);r.setAttribute('y',(b[2]-b[4]/2)*640);
    r.setAttribute('width',b[3]*640);r.setAttribute('height',b[4]*640);r.setAttribute('fill','transparent');
    r.setAttribute('stroke',entry.id===selectedObjectId?'#55d7ff':entry.removed?'#ff5d67':'#ffe84e');r.setAttribute('stroke-width',entry.id===selectedObjectId?'5':'3');
    if(entry.removed)r.setAttribute('stroke-dasharray','10 7');r.style.cursor='pointer';r.style.pointerEvents='all';
    r.addEventListener('click',e=>{e.stopPropagation();selectedObjectId=entry.id;render()});svg.appendChild(r)}}
  $('prev').disabled=pos<=0;$('next').disabled=pos<0||pos>=list.length-1;
}
async function post(url,payload){const r=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  const data=await r.json();if(!r.ok)throw new Error(data.error||'请求失败');return data}
async function saveCursor(){if(currentName)try{await post('/api/cursor',{name:currentName})}catch(e){}}
function move(delta){const list=visible();if(!list.length)return;let i=list.findIndex(x=>x.name===currentName);i=Math.max(0,Math.min(list.length-1,i+delta));currentName=list[i].name;selectedObjectId=null;render();saveCursor()}
async function decide(value){const item=current();if(!item)return;const old=item.decision;history.push({name:item.name,decision:old});
  const anchor=item.order+1;try{await post('/api/decision',{name:item.name,decision:value});item.decision=value;chooseFallback(anchor)}catch(e){history.pop();toast(e.message)}}
async function undo(){const last=history.pop();if(!last){toast('没有可撤销的操作');return}const item=items.find(x=>x.name===last.name);
  try{await post('/api/decision',last);item.decision=last.decision;currentName=item.name;$('filter').value='all';render();toast('已撤销')}catch(e){toast(e.message)}}
async function editObject(remove){const item=current();const entry=item&&item.boxes.find(x=>x.id===selectedObjectId);if(!entry){toast('请先点击一个目标框');return}
  const url=remove?'/api/object/remove':'/api/object/restore';try{await post(url,{name:item.name,object_id:entry.id});await load(false);toast(remove?'已删除单个目标并恢复背景':'已恢复单个目标')}catch(e){toast(e.message)}}
async function applyReview(){const n=items.filter(x=>x.decision==='reject').length;if(!confirm(`将 ${n} 张剔除图片和标签移入 rejected/，确认吗？\n操作可通过改回“保留”并再次应用来恢复。`))return;
  $('apply').disabled=true;try{const data=await post('/api/apply',{});await load(false);toast(`已应用：移出 ${data.moved_to_rejected}，恢复 ${data.restored}`)}catch(e){toast(e.message)}finally{$('apply').disabled=false}}
async function load(useSaved=true){const r=await fetch('/api/state');const data=await r.json();items=data.items;
  currentName=useSaved&&data.cursor&&items.some(x=>x.name===data.cursor)?data.cursor:(currentName&&items.some(x=>x.name===currentName)?currentName:null);
  if(!currentName){const first=items.find(x=>x.decision==='unreviewed')||items[0];currentName=first?first.name:null}render()}
$('prev').onclick=()=>move(-1);$('next').onclick=()=>move(1);$('keep').onclick=()=>decide('keep');$('reject').onclick=()=>decide('reject');
$('removeObject').onclick=()=>editObject(true);$('restoreObject').onclick=()=>editObject(false);
$('undo').onclick=undo;$('apply').onclick=applyReview;$('filter').onchange=()=>chooseFallback(current()?current().order:0);$('showBoxes').onchange=render;
$('jump').onchange=()=>{const n=parseInt($('jump').value,10);if(n>=1&&n<=items.length){$('filter').value='all';currentName=items[n-1].name;selectedObjectId=null;render();saveCursor()}};
document.addEventListener('keydown',e=>{if(['INPUT','SELECT'].includes(document.activeElement.tagName))return;
  const k=e.key.toLowerCase();if(k==='k'||e.key==='Enter')decide('keep');else if(k==='x'||e.key==='Delete')decide('reject');
  else if(k==='r')editObject(true);else if(k==='t')editObject(false);
  else if(k==='a'||e.key==='ArrowLeft')move(-1);else if(k==='d'||e.key==='ArrowRight')move(1);else if(k==='u')undo();
  else if(k==='b'){$('showBoxes').checked=!$('showBoxes').checked;render()}else return;e.preventDefault()});
load();
</script>
</body></html>"""


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class ReviewDataset:
    def __init__(self, dataset: Path) -> None:
        self.dataset = dataset.resolve()
        self.images = self.dataset / "images"
        self.labels = self.dataset / "labels"
        self.rejected = self.dataset / "rejected"
        self.review_dir = self.dataset / "review"
        self.state_path = self.review_dir / "review_state.json"
        self.manifest_path = self.dataset / "manifest.json"
        self.lock = threading.RLock()
        if not self.images.is_dir() or not self.labels.is_dir():
            raise FileNotFoundError("dataset must contain flat images/ and labels/ directories")
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"missing manifest: {self.manifest_path}")
        self.review_dir.mkdir(exist_ok=True)
        self.state = self._load_state()
        self.refresh()

    def _load_state(self) -> dict:
        if self.state_path.is_file():
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            state.setdefault("decisions", {})
            state.setdefault("cursor", None)
            state.setdefault("removed_objects", {})
            return state
        return {
            "version": 1,
            "dataset": str(self.dataset),
            "created_at": now(),
            "updated_at": now(),
            "cursor": None,
            "decisions": {},
            "removed_objects": {},
        }

    def _save_state(self) -> None:
        self.state["updated_at"] = now()
        temporary = self.state_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(self.state, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.state_path)

    @staticmethod
    def _files(folder: Path, extensions: set[str]) -> dict[str, Path]:
        if not folder.is_dir():
            return {}
        return {
            path.stem: path
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in extensions
        }

    def refresh(self) -> None:
        with self.lock:
            active_images = self._files(self.images, IMAGE_EXTENSIONS)
            rejected_images = self._files(self.rejected / "images", IMAGE_EXTENSIONS)
            overlap = set(active_images) & set(rejected_images)
            if overlap:
                raise RuntimeError(f"images exist in active and rejected folders: {sorted(overlap)[:3]}")
            self.image_paths = {**rejected_images, **active_images}
            active_labels = self._files(self.labels, {".txt"})
            rejected_labels = self._files(self.rejected / "labels", {".txt"})
            self.label_paths = {**rejected_labels, **active_labels}
            if set(self.image_paths) != set(self.label_paths):
                missing_labels = sorted(set(self.image_paths) - set(self.label_paths))
                missing_images = sorted(set(self.label_paths) - set(self.image_paths))
                raise RuntimeError(
                    f"image/label mismatch; missing labels={missing_labels[:3]}, "
                    f"missing images={missing_images[:3]}"
                )
            self.order = sorted(self.image_paths)
            valid = set(self.order)
            self.state["decisions"] = {
                name: decision
                for name, decision in self.state["decisions"].items()
                if name in valid and decision in {"keep", "reject", "unreviewed"}
            }
            for name in rejected_images:
                self.state["decisions"].setdefault(name, "reject")
            self.state["removed_objects"] = {
                name: sorted({int(index) for index in indices})
                for name, indices in self.state["removed_objects"].items()
                if name in valid
            }
            self.original_boxes = {}
            self.boxes = {}
            for name in self.order:
                backup_label = self.review_dir / "original_labels" / f"{name}.txt"
                original_label = backup_label if backup_label.is_file() else self.label_paths[name]
                boxes = [list(box) for box in parse_label(original_label)]
                removed = set(self.state["removed_objects"].get(name, []))
                if any(index < 0 or index >= len(boxes) for index in removed):
                    raise RuntimeError(f"invalid removed object index for {name}: {sorted(removed)}")
                self.original_boxes[name] = boxes
                self.boxes[name] = [
                    {"id": index, "values": box, "removed": index in removed}
                    for index, box in enumerate(boxes)
                ]
            self.active_names = set(active_images)
            self._save_state()

    def payload(self) -> dict:
        with self.lock:
            return {
                "cursor": self.state.get("cursor"),
                "items": [
                    {
                        "name": name,
                        "order": index,
                        "decision": self.state["decisions"].get(name, "unreviewed"),
                        "active": name in self.active_names,
                        "boxes": self.boxes[name],
                        "image_version": self.image_paths[name].stat().st_mtime_ns,
                    }
                    for index, name in enumerate(self.order)
                ],
            }

    def set_cursor(self, name: str) -> None:
        with self.lock:
            if name not in self.image_paths:
                raise KeyError(name)
            self.state["cursor"] = name
            self._save_state()

    def decide(self, name: str, decision: str) -> None:
        with self.lock:
            if name not in self.image_paths:
                raise KeyError(name)
            if decision not in {"keep", "reject", "unreviewed"}:
                raise ValueError(decision)
            if decision == "unreviewed":
                self.state["decisions"].pop(name, None)
            else:
                self.state["decisions"][name] = decision
            self.state["cursor"] = name
            self._save_state()

    @staticmethod
    def _move(source: Path, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(destination)
        source.replace(destination)

    def image_path(self, name: str) -> Path:
        with self.lock:
            try:
                return self.image_paths[name]
            except KeyError as error:
                raise FileNotFoundError(name) from error

    def _backup_paths(self, name: str) -> tuple[Path, Path]:
        image = self.image_paths[name]
        return (
            self.review_dir / "original_images" / image.name,
            self.review_dir / "original_labels" / f"{name}.txt",
        )

    def _ensure_object_backup(self, name: str) -> tuple[Path, Path]:
        backup_image, backup_label = self._backup_paths(name)
        backup_image.parent.mkdir(parents=True, exist_ok=True)
        backup_label.parent.mkdir(parents=True, exist_ok=True)
        if not backup_image.is_file():
            shutil.copy2(self.image_paths[name], backup_image)
        if not backup_label.is_file():
            shutil.copy2(self.label_paths[name], backup_label)
        return backup_image, backup_label

    def _background_for(self, name: str) -> Path:
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        for item in manifest.get("items", []) + manifest.get("rejected_items", []):
            if item.get("name") != name:
                continue
            background = item.get("background")
            if not background:
                break
            path = ROOT / "backgrounds" / "m0_res0_static_yolo_640" / background
            if path.is_file():
                return path
            raise FileNotFoundError(f"background not found: {path}")
        raise KeyError(f"manifest record not found: {name}")

    def _render_object_edits(self, name: str) -> None:
        backup_image, backup_label = self._ensure_object_backup(name)
        removed = set(self.state["removed_objects"].get(name, []))
        destination_image = self.image_paths[name]
        destination_label = self.label_paths[name]
        if not removed:
            shutil.copy2(backup_image, destination_image)
            shutil.copy2(backup_label, destination_label)
            return

        image = cv2.imread(str(backup_image), cv2.IMREAD_COLOR)
        background = cv2.imread(str(self._background_for(name)), cv2.IMREAD_COLOR)
        if image is None or background is None:
            raise RuntimeError(f"unable to read image/background for {name}")
        if image.shape != background.shape:
            raise RuntimeError(
                f"shape mismatch for {name}: image={image.shape}, background={background.shape}"
            )
        height, width = image.shape[:2]
        result = image.astype(np.float32)
        boxes = parse_label(backup_label)
        for object_index in sorted(removed):
            _class_id, center_x, center_y, box_width, box_height = boxes[object_index]
            x1 = max(0, int((center_x - box_width / 2) * width) - 5)
            y1 = max(0, int((center_y - box_height / 2) * height) - 5)
            x2 = min(width, int(np.ceil((center_x + box_width / 2) * width)) + 5)
            y2 = min(height, int(np.ceil((center_y + box_height / 2) * height)) + 5)
            mask = np.zeros((height, width), dtype=np.uint8)
            cv2.rectangle(mask, (x1, y1), (max(x1, x2 - 1), max(y1, y2 - 1)), 255, -1)
            mask = cv2.GaussianBlur(mask, (17, 17), 0).astype(np.float32) / 255.0
            alpha = mask[:, :, None]
            result = background.astype(np.float32) * alpha + result * (1.0 - alpha)
        if not cv2.imwrite(
            str(destination_image),
            np.clip(result, 0, 255).astype(np.uint8),
            [cv2.IMWRITE_JPEG_QUALITY, 93],
        ):
            raise RuntimeError(f"unable to write edited image: {destination_image}")
        original_lines = backup_label.read_text(encoding="utf-8").splitlines()
        kept_lines = [line for index, line in enumerate(original_lines) if index not in removed]
        destination_label.write_text(
            "\n".join(kept_lines) + ("\n" if kept_lines else ""),
            encoding="utf-8",
        )

    def edit_object(self, name: str, object_id: int, remove: bool) -> None:
        with self.lock:
            if name not in self.image_paths:
                raise KeyError(name)
            self._ensure_object_backup(name)
            original_count = len(self.original_boxes[name])
            if object_id < 0 or object_id >= original_count:
                raise ValueError(f"object index out of range: {object_id}")
            removed = set(self.state["removed_objects"].get(name, []))
            if remove:
                removed.add(object_id)
            else:
                removed.discard(object_id)
            if removed:
                self.state["removed_objects"][name] = sorted(removed)
            else:
                self.state["removed_objects"].pop(name, None)
            self._render_object_edits(name)
            self._save_state()
            self.refresh()
            self._update_manifest()

    def _update_manifest(self) -> None:
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        all_records = manifest.get("items", []) + manifest.get("rejected_items", [])
        records = {item["name"]: item for item in all_records}
        active_records = []
        rejected_records = []
        for name in self.order:
            item = records.get(name, {"name": name, "split": "all", "objects": len(self.boxes[name])})
            decision = self.state["decisions"].get(name, "unreviewed")
            item["review_decision"] = decision
            removed = set(self.state["removed_objects"].get(name, []))
            if "original_foregrounds" not in item:
                item["original_foregrounds"] = list(item.get("foregrounds", []))
            original_foregrounds = item.get("original_foregrounds", [])
            item["foregrounds"] = [
                foreground
                for index, foreground in enumerate(original_foregrounds)
                if index not in removed
            ]
            item["removed_object_indices"] = sorted(removed)
            item["objects"] = sum(not box["removed"] for box in self.boxes[name])
            if name in self.active_names:
                active_records.append(item)
            else:
                rejected_records.append(item)
        if "generation_summary" not in manifest:
            manifest["generation_summary"] = manifest.get("summary", {}).copy()
        objects = sum(int(item.get("objects", 0)) for item in active_records)
        manifest["items"] = active_records
        manifest["rejected_items"] = rejected_records
        manifest["summary"] = {
            "images": len(active_records),
            "all": len(active_records),
            "objects": objects,
            "empty": sum(int(item.get("objects", 0)) == 0 for item in active_records),
        }
        decisions = self.state["decisions"]
        manifest["manual_review"] = {
            "updated_at": now(),
            "total_generated": len(self.order),
            "active_images": len(active_records),
            "rejected_images": len(rejected_records),
            "marked_keep": sum(value == "keep" for value in decisions.values()),
            "marked_reject": sum(value == "reject" for value in decisions.values()),
            "unreviewed": sum(name not in decisions for name in self.order),
            "partially_edited_images": len(self.state["removed_objects"]),
            "removed_objects": sum(
                len(indices) for indices in self.state["removed_objects"].values()
            ),
            "state_file": str(self.state_path),
            "rejected_directory": str(self.rejected),
        }
        temporary = self.manifest_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.manifest_path)

    def apply(self) -> dict:
        with self.lock:
            moved = 0
            restored = 0
            rejected_images = self.rejected / "images"
            rejected_labels = self.rejected / "labels"
            for name in self.order:
                decision = self.state["decisions"].get(name, "unreviewed")
                image = self.image_paths[name]
                label = self.label_paths[name]
                is_active = name in self.active_names
                if decision == "reject" and is_active:
                    self._move(image, rejected_images / image.name)
                    self._move(label, rejected_labels / label.name)
                    moved += 1
                elif decision != "reject" and not is_active:
                    self._move(image, self.images / image.name)
                    self._move(label, self.labels / label.name)
                    restored += 1
            self.refresh()
            self._update_manifest()

        verifier = ROOT / "verify_dataset.py"
        completed = subprocess.run(
            [sys.executable, str(verifier), "--dataset", str(self.dataset)],
            text=True,
            capture_output=True,
            timeout=120,
            check=False,
        )
        if completed.returncode != 0:
            verification = (completed.stderr or completed.stdout)[-1200:]
        else:
            verification = "ok"
        return {
            "moved_to_rejected": moved,
            "restored": restored,
            "verification": verification,
        }


def make_handler(review: ReviewDataset):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, payload: dict, status: int = 200) -> None:
            self.send_bytes(
                json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                "application/json; charset=utf-8",
                status,
            )

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self.send_bytes(PAGE.encode("utf-8"), "text/html; charset=utf-8")
                return
            if parsed.path == "/api/state":
                self.send_json(review.payload())
                return
            if parsed.path.startswith("/image/"):
                name = unquote(parsed.path.removeprefix("/image/"))
                if "/" in name or "\\" in name:
                    self.send_json({"error": "invalid image name"}, 400)
                    return
                try:
                    path = review.image_path(name)
                except FileNotFoundError:
                    self.send_json({"error": "image not found"}, 404)
                    return
                self.send_bytes(path.read_bytes(), mimetypes.guess_type(path.name)[0] or "image/jpeg")
                return
            if parsed.path == "/favicon.ico":
                self.send_bytes(b"", "image/x-icon", 204)
                return
            self.send_json({"error": "not found"}, 404)

        def read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 1024 * 1024:
                raise ValueError("request too large")
            return json.loads(self.rfile.read(length) or b"{}")

        def do_POST(self) -> None:
            try:
                payload = self.read_json()
                if self.path == "/api/decision":
                    review.decide(str(payload["name"]), str(payload["decision"]))
                    self.send_json({"ok": True})
                elif self.path == "/api/cursor":
                    review.set_cursor(str(payload["name"]))
                    self.send_json({"ok": True})
                elif self.path == "/api/object/remove":
                    review.edit_object(str(payload["name"]), int(payload["object_id"]), True)
                    self.send_json({"ok": True})
                elif self.path == "/api/object/restore":
                    review.edit_object(str(payload["name"]), int(payload["object_id"]), False)
                    self.send_json({"ok": True})
                elif self.path == "/api/apply":
                    self.send_json(review.apply())
                else:
                    self.send_json({"error": "not found"}, 404)
            except (KeyError, ValueError, FileNotFoundError, FileExistsError) as error:
                self.send_json({"error": str(error)}, 400)
            except Exception as error:
                self.send_json({"error": f"{type(error).__name__}: {error}"}, 500)

    return Handler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--check", action="store_true", help="Validate inputs and exit.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    review = ReviewDataset(args.dataset)
    payload = review.payload()
    print(
        json.dumps(
            {
                "dataset": str(review.dataset),
                "items": len(payload["items"]),
                "review_state": str(review.state_path),
                "rejected_directory": str(review.rejected),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if args.check:
        return
    server = ThreadingHTTPServer((args.host, args.port), make_handler(review))
    url = f"http://{args.host}:{args.port}"
    print(f"Open {url} to review the dataset. Press Ctrl+C here to stop.", flush=True)
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nReview state saved. Server stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
