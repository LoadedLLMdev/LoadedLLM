function fixture() {
    const root = 'D:\\Models';
    const liquid = 'LiquidAI/LFM3-Omni-2B';
    const qwen = 'AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF';
    const inkling = 'unsloth/Inkling-2-Mini-GGUF';
    const med = 'google/medgemma';
    const lfmPath = root + '\\Hugging Face\\LiquidAI\\LFM3-Omni-2B';
    const inklingPath = root + '\\Hugging Face\\unsloth\\Inkling-2-Mini-GGUF';
    const weight = (group, title, path, overrides) => ({ group, title, path, root, variant: 'main', size: 1000, added: 1,
      filename: path.split('\\').at(-1), format: 'SafeTensors', facts: { elements: 2000000000 }, ...overrides });
    const files = [weight('liquid','LFM3-Omni-2B',lfmPath+'\\model.safetensors'),
      weight('tokenizer','audio tokenizer',lfmPath+'\\audio_tokenizer\\model.safetensors'),
      weight('inkling','Inkling-2-Mini',inklingPath+'\\Inkling-2-Mini-Q3_K_M.gguf',{size:13631779296, added:42, format:'GGUF',facts:{architecture:'inkling2_loop',quantization:'Q3_K_M',elements:26070390272}}),
      weight('inkling-projector','Inkling-2-Mini',inklingPath+'\\mmproj-BF16.gguf',{size:641805760,format:'GGUF',facts:{architecture:'clip',quantization:'BF16',elements:318256128}}),
      weight('inkling-drafter','Src_B35740',inklingPath+'\\dspark-Inkling-2-Mini-Q8_0.gguf',{size:503889952,format:'GGUF',facts:{architecture:'dflash',quantization:'Q8_0',elements:368489482}}),
      ...[1,2].map((n) => weight('qwen', 'Qwen4-35B-A3B-Uncensored', `${root}\\Qwen-shard-${n}.gguf`, {size:n===1?24463768432:14091036168,added:40,format:'GGUF', shard:[n,2], facts:{elements: n===1 ? 35896231808 : 20480458752, quantization:'Q4_K_M'}})),
      ...[['LFM3-1.7B','LiquidAI',1700000000,3457448673,41],['LFM3-VL-2B','LiquidAI',1900000000,3833258312,40.5],
        ['Ternary-Bonsai-2.5-27B','prism-ml',26900000000,7913477243,40.2]].map(([title,organization,parameters,size,added]) => weight(title,title,`${root}\\${title}.gguf`,
          {size,added,format:'GGUF', facts:{parameters,organization,quantization:title.startsWith('LFM')?'BF16':null}}))];
    files.push(weight('liquid','LFM3-Omni-2B',lfmPath+'\\quant\\second.gguf',{variant:'other',size:1430000000,format:'GGUF',facts:{quantization:'Q4_K_M'}}));
    files[0].added = 40.4;
    files[0].size = 4337916969;
    files[0].facts = {parameters:2200000000, organization:'LiquidAI', quantization:'BF16'};
    files[1].size = 139681843;
    const repo = {id:qwen, facts:{organization:'AtomicChat', parameters:35000000000, parameterNote:'35B core, 3B active', inputs:'Text, images', outputs:'Text', capabilities:['image-text-to-text','vision']}, related:[{name:'model.gguf', size:2030}]};
    const inklingRepo = {id:inkling, facts:{organization:'unsloth',parameters:26070390272}};
    const catalog = {revision:1, roots:[{path:root},{path:'D:\\LLMs'}], files,
      profiles:{inkling:{favorite:false, tags:[], collections:[], facts:{organization:'Personal'}, notes:'Quantized locally (Q3_K_M) with LoadedLLM.'}},
      remote:{liquid:{id:liquid, facts:{}}, tokenizer:{id:liquid, facts:{}}, qwen:repo,
      inkling:inklingRepo, 'inkling-projector':inklingRepo, 'inkling-drafter':inklingRepo}, collections:[], offline:false, autoLookup:false, scanning:false, drives:{'D:':{total:2001111162880,free:1693967581184}}};
    const job = (id,repo,name,state,gb,done,rate=0) => ({id,root,repo,state,file:{name,size:Math.round(gb*2**30)},
      received:Math.round(done*2**30),total:Math.round(gb*2**30),speed:rate*2**20});
    let jobs = [job('1',qwen,'Qwen4-Q4_K_M-00001-of-00002.gguf','complete',18,18),
      job('2',qwen,'Qwen4-Q4_K_M-00002-of-00002.gguf','running',17.9,4.36,42.5),
      job('3',qwen,'config.json','complete',0.000003,0.000003),
      job('4',liquid,'model.safetensors','paused',4.04,1.27),
      job('5',inkling,'Inkling-2-Mini-Q3_K_M.gguf','complete',12.7,12.7),
      job('6',med,'model.gguf','complete',14.9,14.9)];
    const fresh = location.hash === '#welcome' || document.documentElement.hasAttribute('data-welcome');
    if (fresh) {
      localStorage.removeItem('setupComplete');
      catalog.roots = [];
      catalog.files = [];
      jobs = [];
    }
    let lastTick=Date.now();
    function updateTransfers(){
      const now=Date.now();
      for(const j of jobs) if(j.state==='running'){
        j.received=Math.min(j.total,j.received+Math.round(j.speed*(now-lastTick)/1000));
        if(j.received===j.total){j.state='complete';j.speed=0;}
      }
      lastTick=now;
    }    // In-memory sample only. The standalone preview never opens or modifies files.
    const storePath = root+'\\LoadedLLM Archives';
    const exampleFiles = files.filter(f=>f.path.startsWith(inklingPath)).map(f=>({
      originalPath:f.path,relPath:f.filename,format:f.format,byteLen:f.size
    }));
    let archived = [{modelId:'inkling',title:'Inkling-2-Mini',originalBytes:exampleFiles.reduce((n,f)=>n+f.byteLen,0),
      exclusivePhysicalBytes:12200000000,files:exampleFiles,fileCount:exampleFiles.length,
      verifiedSha256:false,sharedWithModels:[],dedupedBytes:0,deltaChunks:0}], task = null;
    if (fresh) archived = [];
    const sum = (rows, key) => rows.reduce((total, row) => total + row[key], 0);
    function sampleEstimate(args) {
      const models = args.models.map(m => {
        const originalBytes = files.filter(f => m.files.includes(f.path)).reduce((n, f) => n + f.size, 0);
        const estimatedSavingsPct = {fast: 8, balanced: 12, max: 14}[args.mode];
        const estimatedSavedBytes = Math.round(originalBytes * estimatedSavingsPct / 100);
        return {modelId:m.id, title:m.title, originalBytes, estimatedSavedBytes, estimatedSavingsPct,
          estimatedStoredBytes:originalBytes-estimatedSavedBytes, primaryDtype:'Demo'};
      });
      const totalOriginalBytes = sum(models,'originalBytes'), totalEstimatedSavedBytes = sum(models,'estimatedSavedBytes');
      return {models,totalOriginalBytes,totalEstimatedSavedBytes,totalEstimatedStoredBytes:totalOriginalBytes-totalEstimatedSavedBytes,
        totalSavingsPct:100*totalEstimatedSavedBytes/Math.max(totalOriginalBytes,1),warning:'Sample estimate only. No files are read in this preview.'};
    }
    function overview() {
      if (task?.state==='running') {
        const fraction = Math.min(1,(Date.now()-task.started)/6500);
        const i = Math.min(task.modelCount-1,Math.floor(fraction*task.modelCount));
        task.modelIndex=i+1;
        task.progress = {modelTitle:task.models[i].title,stage:'Preview simulation',bytesTotal:task.totalOriginalBytes,
          bytesDone:Math.floor(task.totalOriginalBytes*fraction),speedBps:0};
        if(fraction===1){
          task.state='done';
          for(const m of task.models) {
            archived=archived.filter(a=>a.modelId!==m.modelId);
            archived.push({...m,exclusivePhysicalBytes:m.estimatedStoredBytes,files:task.fileLists[m.modelId],fileCount:task.counts[m.modelId],
              verifiedSha256:false,sharedWithModels:[],dedupedBytes:0,deltaChunks:0});
          }
        }
      }
      const totalLogicalBytes=sum(archived,'originalBytes'),totalPhysicalBytes=sum(archived,'exclusivePhysicalBytes');
      const totalSavedBytes=totalLogicalBytes-totalPhysicalBytes;
      return {storePath:catalog.roots.length ? storePath : '',job:task && {...task},summary:{models:[...archived],modelCount:archived.length,totalLogicalBytes,
        liveBlobCount:Math.ceil(totalPhysicalBytes/(16*1024*1024)),
        totalPhysicalBytes,totalSavedBytes,savingsPct:100*totalSavedBytes/Math.max(1,totalLogicalBytes)}};
    }
    let quantJob = null;
    const presets = ['Q4_K_M','Q5_K_M','Q6_K','Q8_0','IQ4_XS','Q3_K_M','Q2_K'].map(name => ({name,baseType:name,fromUnslothHeader:false,tensorTypes:[]}));
    window.__TAURI_INTERNALS__ = { invoke: async (name, args = {}) => {
      if (name === 'license_notices') return 'See LICENSE and THIRD_PARTY_LICENSES.md in the source package.';
      if (name === 'quant_tool_info') {
        if (quantJob?.state==='running') {
          quantJob.percent=Math.min(100,(Date.now()-quantJob.start)/45);
          if(quantJob.percent>=100) quantJob.state='done';
        }
        return {installed:true,source:'preview',job:quantJob && {...quantJob}};
      }
      if (name==='quant_list_recipes') return {recipeKey:'demo',hasImatrix:false,cached:[],presets};
      if (name==='quant_fetch_recipes') throw Error('Recipe downloads are available in the desktop app.');
      if (name==='quant_start') {
        quantJob={state:'running',start:Date.now(),stage:'quantizing',modelTitle:args.request.title,
          recipeName:args.request.recipeName,percent:0,message:'Preview only. No files are written.'};
        return;
      }
      if (name==='quant_cancel' && quantJob) {quantJob.state='cancelled';return;}
      if (name==='quant_clear_job') {quantJob=null;return;}
      if (name === 'catalog') return args.revision === catalog.revision ? null : structuredClone(catalog);
      if (name === 'offline_mode' || name === 'set_auto_lookup') {
        if (name === 'offline_mode') {
          catalog.offline=args.offline;
          if (args.offline) for(const j of jobs) if(['queued','running'].includes(j.state)){j.state='paused';j.speed=0;}
        } else catalog.autoLookup=args.enabled;
        catalog.revision++;
        return;
      }
      if (name === 'scan') {
        catalog.scanning=true;
        catalog.revision++;
        setTimeout(()=>{catalog.scanning=false;catalog.revision++;},1500);
        return;
      }
      if(name==='remove_root'){
        catalog.roots=catalog.roots.filter(r=>r.path!==args.root);
        catalog.files=catalog.files.filter(f=>f.root!==args.root);
        for(const j of jobs) if(j.root===args.root && j.state!=='complete'){j.state='paused';j.speed=0;}
        catalog.revision++;
        return;
      }
      if(name==='choose_folders' && fresh && !catalog.roots.length) {
        catalog.roots=[{path:root}];
        catalog.scanning=true;
        catalog.revision++;
        setTimeout(()=>{
          if (catalog.roots.length) catalog.files=files;
          catalog.scanning=false;
          catalog.revision++;
        },2100);
        return 1;
      }
      if(name==='search_hub') return [inkling,qwen,liquid,med].filter(id=>
        (!args.ggufOnly || id.endsWith('GGUF')) && id.toLowerCase().includes(args.query.toLowerCase())
      ).map(id=>({id,owner:id.split('/')[0],name:id.split('/')[1],gguf:id.endsWith('GGUF'),tags:[],likes:0,downloads:0}));
      if(['choose_folders','export_archive','import_archive'].includes(name)) throw Error('Preview only. File dialogs are available in the desktop app.');
      if (name === 'transfer_list') { updateTransfers(); return jobs.map(j=>({...j})); }
      if (name === 'transfer_action') {
        updateTransfers();
        for(const j of jobs) if(args.ids.includes(j.id) && j.state!=='complete'){
          j.state=args.pause?'paused':'running';
          j.speed=args.pause?0:42.5*2**20;
        }
        return;
      }
      if (name === 'load_repo') return {id:args.repo, facts:{}, related:[
        ...['UD-Q3_K_XL','UD-Q4_K_XL','Q4_K_M','Q5_K_M','Q6_K','Q8_0','BF16'].map((q,i)=>({
          name:'sample-'+q+'.gguf',size:Math.round([2.36,2.97,2.89,3.52,4.19,4.7,8.67][i]*2**30)
        })),{name:'mmproj-BF16.gguf',size:977105060},{name:'config.json',size:1890}]};
      if (name === 'cached_repo') return repo;
      if (name === 'start_download') throw Error('Preview only. No files were downloaded.');
      if (name === 'remove_transfers') { jobs = jobs.filter(x => !(args.ids.includes(x.id) && (args.cancel ? x.state !== 'complete' : x.state === 'complete'))); return; }
      if(name==='archive_store_info') return overview();
      if(name==='archive_estimate') return sampleEstimate(args);
      if(name==='archive_start') {
        task={...sampleEstimate(args),started:Date.now(),state:'running',kind:'archive',modelCount:args.models.length,
          fileLists:Object.fromEntries(args.models.map(m=>[m.id,files.filter(f=>m.files.includes(f.path)).map(f=>({originalPath:f.path,relPath:f.filename,format:f.format,byteLen:f.size}))])),counts:Object.fromEntries(args.models.map(m=>[m.id,m.files.length])),results:[],message:'Preview only. No files were changed.'};
        return;
      }
      if(name==='archive_cancel' && task) {task.state='cancelled';return;}
      if(name==='archive_clear_job') {task=null;return;}
      if(name.startsWith('archive_') || name==='choose_archive_store') throw Error('Preview only. File operations are available in the desktop app.');
      if(name==='delete_model'){
        const selected = new Set(args.paths);
        if(!window.confirm('Preview only. Remove '+selected.size+' sample files until you reload? No files on disk will change.')) return false;
        catalog.files=catalog.files.filter(f=>!selected.has(f.path));
        catalog.revision++;
        return true;
      }
      if(name==='reveal_file') throw Error('Preview only. Explorer opens in the Windows app.');
    }};
  }
fixture();






