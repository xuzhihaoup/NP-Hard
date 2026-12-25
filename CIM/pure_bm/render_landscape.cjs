// Offline static and video exports. Requires Node, Playwright, Chrome and ffmpeg.
const { chromium } = require("playwright");
const { spawn } = require("node:child_process");
const { once } = require("node:events");
const { pathToFileURL } = require("node:url");
const path = require("node:path");
const assert = require("node:assert/strict");

const url = pathToFileURL(path.join(__dirname, "sudoku_landscape.html")).href;
const output = path.join(__dirname, "outputs/bit-bm-v1/landscape");

async function clip(page) {
  const fps = 24, frames = fps * 20;
  const video = spawn("ffmpeg", [
    "-v","error","-y","-f","image2pipe","-framerate",String(fps),"-i","-",
    "-c:v","libx264","-threads","4","-preset","fast","-crf","15","-pix_fmt","yuv420p",
    "-movflags","+faststart",path.join(output,"landscape.mp4")
  ], {stdio:["pipe","ignore","inherit"]});
  const complete = once(video,"exit");
  try {
    for (let i=0;i<frames;i++) {
      await page.evaluate(progress => {
        // Interpolate the view alone. Each path step is a discrete state.
        angle=.94+.44*Math.sin(2*Math.PI*progress);
        elev=.9+.115*Math.sin(4*Math.PI*progress);
        const j=clamp(Math.floor((progress-.06)*24),0,D.moves.length);
        if (step!==j) go(j); else draw();
      },i/frames);
      const frame = await page.screenshot({type:"png"});
      if (!video.stdin.write(frame)) await once(video.stdin,"drain");
    }
  } finally { video.stdin.end() }
  const [status] = await complete;
  assert.equal(status,0);
}

async function render() {
  const browser = await chromium.launch({channel:"chrome",headless:true,chromiumSandbox:true,
    args:["--disable-gpu","--disable-background-networking","--no-first-run"]});
  const errors=[];
  async function open(dpr,query="") {
    const p=await browser.newPage({viewport:{width:1540,height:1056},deviceScaleFactor:dpr,acceptDownloads:true});
    p.on("pageerror",e=>errors.push(e.message));
    await p.route(/https?:.*/,r=>r.abort());
    await p.goto(url+query);
    await p.evaluate(()=>document.fonts.ready);
    return p;
  }
  try {
    const p=await open(2,"?poster");
    for (const [i,name] of ["overview","cim76478","cim407015"].entries()) {
      await p.evaluate(i=>setup(i),i);
      await p.screenshot({path:path.join(output,name+".png"),fullPage:true});
    }
    await p.close();
    const inspect=await open(1);
    for (let i=0;i<3;i++) {
      await inspect.selectOption("#puzzle",String(i));
      const check=await inspect.evaluate(()=>{
        for(let y=0;y<=Y;y++)for(let x=0;x<=X;x++){
          const b=values(x,y),k=b.reduce((a,v)=>a+v,0);
          const L=D.edges.reduce((a,[i,j])=>a+b[i]*b[j],0);
          if(-2*k+8*L!==at(x,y))throw Error("vertex mismatch");
          if(!D.given.every((v,cell)=>v<0||b[cell*9+v]))throw Error("clue changed");
        }
        for(let j=0;j<D.coords.length;j++) {
          go(j);
          if($("en").textContent!==labelEnergy(D.heights[j]) || $("conf").textContent!=="0")
            throw Error("profile mismatch");
        }
        switchTab(true);
        for(let j=0;j<D.plateau.positions.length;j++) {
          node=j;board();
          if($("en").textContent!=="−158"||$("count").textContent!=="79")throw Error("plateau mismatch");
        }
        switchTab(false);go(0);
        return [D.number,(X+1)*(Y+1),D.moves.length,D.plateau.positions.length]
      });
      console.log("Verified puzzle, vertices, flips, plateau",check);
      const pending=inspect.waitForEvent("download");
      await inspect.click("#csv");
      const file=await pending;
      await file.saveAs(path.join(output,file.suggestedFilename()));
    }
    await inspect.selectOption("#puzzle","0");
    await inspect.click("#next");
    assert.equal(await inspect.locator("#en").textContent(),"−156");
    await inspect.click("#plateauTab");
    await inspect.click("#next");
    assert.equal(await inspect.locator("#en").textContent(),"−158");
    await inspect.screenshot({path:path.join(output,"plateau.png"),fullPage:true});
    await inspect.close();
    if(process.argv.includes("--video")){
      const movie=await open(1,"?poster");
      await clip(movie);
    }
    assert.deepEqual(errors,[]);
  } finally { await browser.close() }
}
render().catch(e=>{console.error(e);process.exitCode=1});
