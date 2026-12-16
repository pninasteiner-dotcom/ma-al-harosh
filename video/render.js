// Renders animation.html frame by frame and pipes PNGs into ffmpeg with the soundtrack.
// usage: node render.js <soundtrack.wav> <out.mp4> [fps]
const {chromium}=require('playwright');const {spawn}=require('child_process');const path=require('path');
(async()=>{
  const [wav,out,fpsArg]=process.argv.slice(2);const fps=+(fpsArg||30);
  const b=await chromium.launch();const pg=await b.newPage({viewport:{width:1920,height:1080}});
  await pg.goto('file://'+path.resolve(__dirname,'animation.html')+'?capture');await pg.evaluate(()=>window.fontsReady);
  const end=await pg.evaluate(()=>T_END);const n=Math.ceil(end*fps);
  const ff=spawn('ffmpeg',['-loglevel','error','-y','-f','image2pipe','-framerate',String(fps),'-i','-','-i',wav,
    '-c:v','libx264','-preset','slow','-crf','18','-pix_fmt','yuv420p','-c:a','aac','-b:a','192k','-shortest','-movflags','+faststart',out],{stdio:['pipe','inherit','inherit']});
  const cvs=await pg.$('canvas');
  for(let i=0;i<n;i++){await pg.evaluate(t=>render(t),i/fps);const buf=await cvs.screenshot({type:'png'});
    if(!ff.stdin.write(buf))await new Promise(r=>ff.stdin.once('drain',r));if(i%300==0)console.log('frame',i,'/',n);}
  ff.stdin.end();await new Promise(r=>ff.on('close',r));await b.close();console.log('done',out);
})();
