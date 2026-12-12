const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');

const roots = [path.resolve(__dirname, '../app')];
function harness(root) {
  const nodes = new Map();
  function node() { return { value: '', hidden: true, textContent: '', children: [], dataset: {}, style: {},
    classList: { add() {}, remove() {}, toggle() {} },
    firstElementChild: { style: {} }, lastElementChild: {},
    append(...items) { this.children.push(...items); }, replaceChildren() { this.children = []; },
    setAttribute() {}, removeAttribute() {}, addEventListener() {}, focus() {}, showModal() {}, pause() {} }; }
  const $ = id => { if (!nodes.has(id)) nodes.set(id, node()); return nodes.get(id); };
  const requests = [];
  class AudioContext {
    resume() { return Promise.resolve(); } close() { return Promise.resolve(); }
    createAnalyser() { return { fftSize: 1024, getFloatTimeDomainData() {}, connect() { return this; } }; }
    createGain() { return { gain: {}, connect() {} }; }
    createMediaStreamSource() { return { connect() {} }; }
    decodeAudioData() { return Promise.reject(new Error('test unreadable recording')); }
  }
  class MediaRecorder { constructor() { this.mimeType = 'audio/webm'; } start() {} }
  const context = { document: { getElementById: $, createElement: node }, window: { MediaRecorder, YSSPlaybackQueue: require(path.join(root, 'web/player-core.js')), YSSLengthUI: require(path.join(root, 'web/length-ui.js')) },
    navigator: { mediaDevices: { getUserMedia: async () => ({ getTracks: () => [] }) } },
    AudioContext, MediaRecorder, performance: { now: () => 0 }, setInterval: () => 1, clearInterval() {},
    Blob, File, URL, setTimeout() {}, clearTimeout() {},
    fetch: async (url, init) => { requests.push({ url, init }); return { ok: false, status: 400, json: async () => ({ detail: 'intercepted; no backend' }) }; } };
  const code = fs.readFileSync(path.join(root, 'web/app.js'), 'utf8');
  vm.runInNewContext(code.replace('  boot();', '  globalThis.ui = { openVoiceDialog, recReset, startRecording, finishRecording, trainVoice, extractVoiceClip, updateVoiceType, pickClip, renderVoices, wire, state, rec, trim, trimSetRange, trimApplyPreset, fillVoiceTrainSettings, getVoiceTrainSettings, VT_PRESETS };'), context);
  return { ...context.ui, $, requests };
}
for (const root of roots) {
  test(`${root}: labelled reference recording choices and correction explanation`, () => {
    const html = fs.readFileSync(path.join(root, 'web/index.html'), 'utf8');
    assert.match(html, /<label[^>]*for="voiceRecordingType"/);
    const select = html.match(/<select[^>]*id="voiceRecordingType"[^>]*>([\s\S]*?)<\/select>/);
    assert.ok(select, 'recording type select missing');
    assert.deepEqual([...select[1].matchAll(/value="([^"]+)"/g)].map(m => m[1]), ['talking', 'singing', 'rapping']);
    assert.match(html, /reference recording[^<]*not[^<]*song genre/i);
    assert.match(html, /speech-to-song pitch correction/i);
    assert.match(html, /singing[^<]*rapping[^<]*skip/i);
  });
  test(`${root}: opening defaults talking; reset follows selection`, () => {
    const h = harness(root);
    h.$('voiceRecordingType').value = 'rapping'; h.openVoiceDialog();
    assert.equal(h.$('voiceRecordingType').value, 'talking');
    for (const [type, verb] of [['talking', 'talk'], ['singing', 'sing'], ['rapping', 'rap']]) {
      h.$('voiceRecordingType').value = type; h.recReset();
      assert.match(h.$('recHint').textContent, new RegExp(verb, 'i'));
    }
  });
  test(`${root}: active guidance and failed recording follow chosen type; script talking only`, async () => {
    const h = harness(root);
    for (const [type, verb] of [['talking', 'talk'], ['singing', 'sing'], ['rapping', 'rap']]) {
      h.$('voiceRecordingType').value = type; await h.startRecording();
      assert.equal(h.$('recScript').hidden, type !== 'talking');
      assert.match(h.$('recHint').textContent, new RegExp(verb, 'i'));
      await h.finishRecording();
      assert.match(h.$('recHint').textContent, new RegExp(verb, 'i'));
      h.rec.on = false;
    }
  });
  test(`${root}: training request sends exact chosen type (intercepted, no backend)`, async () => {
    const h = harness(root);
    for (const type of ['talking', 'singing', 'rapping']) {
      h.$('voiceRecordingType').value = type; h.$('voiceName').value = 'UI test';
      h.state.clip = { name: 'reference.wav' }; await h.trainVoice(false);
      const req = h.requests.at(-1);
      assert.equal(new URL(req.url, 'http://ui.test').searchParams.get('recording_type'), type);
      assert.equal(req.init.method, 'POST');
    }
  });
  test(`${root}: selected hint shows recording type with legacy talking fallback`, () => {
    const h = harness(root);
    for (const type of [undefined, 'singing', 'rapping']) {
      h.state.voices = [{ name: 'Existing voice', recording_type: type }]; h.state.voice = 'Existing voice';
      h.renderVoices();
      assert.match(h.$('voiceHint').textContent, new RegExp(type || 'talking', 'i'));
    }
  });
  test(`${root}: waveform cropper markup, 30/60/90s presets, and trimmed request params`, async () => {
    const html = fs.readFileSync(path.join(root, 'web/index.html'), 'utf8');
    assert.match(html, /id="voiceTrimmer"/);
    assert.match(html, /id="trimCanvas"/);
    assert.match(html, /data-trim-sec="30"/);
    assert.match(html, /data-trim-sec="60"/);
    assert.match(html, /data-trim-sec="90"/);
    assert.match(html, /id="trimExtractBtn"/);
    assert.match(html, /id="voiceIsolate"/);
    const h = harness(root);
    h.$('voiceName').value = 'Trimmed voice';
    h.$('voiceRecordingType').value = 'singing';
    h.state.clip = { name: 'vocal.flac' };
    h.$('voiceIsolate').checked = true;
    h.trim.duration = 180;
    h.trimSetRange(25, 85);
    h.trimApplyPreset(60);
    assert.equal(h.trim.start, 25);
    assert.equal(h.trim.end, 85);
    await h.extractVoiceClip();
    const extReq = h.requests.at(-1);
    const extUrl = new URL(extReq.url, 'http://ui.test');
    assert.equal(extUrl.pathname, '/api/voices/extract');
    assert.equal(extUrl.searchParams.get('start_s'), '25.00');
    assert.equal(extUrl.searchParams.get('end_s'), '85.00');
    await h.trainVoice(false);
    const req = h.requests.at(-1);
    const params = new URL(req.url, 'http://ui.test').searchParams;
    assert.equal(params.get('start_s'), '25.00');
    assert.equal(params.get('end_s'), '85.00');
    assert.equal(params.get('isolate_vocals'), '1');
    assert.equal(params.get('recording_type'), 'singing');
    assert.match(html, /id="voiceTypeSeg"/);
    assert.match(html, /id="rcTypeSeg"/);
    await h.updateVoiceType('Trimmed voice', 'rapping');
    const patchReq = h.requests.at(-1);
    assert.equal(patchReq.init.method, 'PATCH');
    assert.equal(patchReq.url, '/api/voices/Trimmed%20voice');
    assert.deepEqual(JSON.parse(patchReq.init.body), { recording_type: 'rapping' });
  });
  test(`${root}: advanced voice training settings markup, presets, and request forwarding`, async () => {
    const html = fs.readFileSync(path.join(root, 'web/index.html'), 'utf8');
    for (const id of ['voiceAdv', 'vtPresets', 'vtSteps', 'vtReplay', 'vtBatch', 'vtLr', 'vtFreeze', 'vtSummary']) {
      assert.match(html, new RegExp(`id="${id}"`), `missing #${id}`);
    }
    const h = harness(root);
    h.openVoiceDialog();
    assert.equal(h.$('vtSteps').value, '300');
    assert.equal(h.$('vtReplay').value, '50');
    assert.equal(h.$('vtBatch').value, '2');
    assert.equal(h.$('vtLr').value, '1e-5');
    assert.equal(h.$('vtFreeze').checked, true);
    h.fillVoiceTrainSettings(h.VT_PRESETS.upstream);
    assert.equal(h.$('vtSteps').value, '1000');
    assert.equal(h.$('vtReplay').value, '0');
    assert.equal(h.$('vtFreeze').checked, false);
    assert.match(h.$('vtSummary').textContent, /2,000 target voice slices/);
    h.$('voiceName').value = 'Singer A';
    h.$('voiceRecordingType').value = 'singing';
    h.state.clip = { name: 'singer.wav' };
    await h.trainVoice(false);
    const params = new URL(h.requests.at(-1).url, 'http://ui.test').searchParams;
    assert.equal(params.get('training_steps'), '1000');
    assert.equal(params.get('batch_size'), '2');
    assert.equal(params.get('learning_rate'), '1e-5');
    assert.equal(params.get('replay_ratio'), '0.00');
    assert.equal(params.get('freeze_regulator'), '0');
  });
  test(`${root}: voice engine toggle markup and YingMusic-SVC hint / reclone forwarding`, async () => {
    const html = fs.readFileSync(path.join(root, 'web/index.html'), 'utf8');
    for (const id of ['voiceEngineRow', 'voiceEngineSeg', 'rcEngineRow', 'rcEngineSeg', 'rcStrengthWrap', 'rcStrengthHint']) {
      assert.match(html, new RegExp(`id="${id}"`), `missing #${id}`);
    }
    assert.match(html, /data-vengine="seedvc"/);
    assert.match(html, /data-vengine="yingmusic"/);
    const h = harness(root);
    h.state.voices = [{ name: 'Neysa', recording_type: 'singing', has_preview: true, steps: 300 }];
    h.state.voice = 'Neysa';
    h.state.voiceEngine = 'yingmusic';
    h.renderVoices();
    assert.equal(h.$('voiceEngineRow').hidden, false);
    assert.match(h.$('voiceHint').textContent, /YingMusic-SVC/);
    assert.match(h.$('voiceHint').textContent, /zero-shot/);
  });
}
