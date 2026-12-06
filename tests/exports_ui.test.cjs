'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');

const html = fs.readFileSync(path.resolve(__dirname, '../app/web/index.html'), 'utf8');
const js = fs.readFileSync(path.resolve(__dirname, '../app/web/app.js'), 'utf8');

test('v1.5 export format picker, ABC download buttons, and opt-in autoplay markup', () => {
  for (const id of ['dlFormat', 'dlMp3', 'dlAbc', 'coverDlAbc', 'chkAutoplay']) {
    assert.match(html, new RegExp(`id="${id}"`), `Missing #${id}`);
  }
  for (const fmt of ['mp3', 'm4a', 'wav', 'flac', 'ogg']) {
    assert.match(html, new RegExp(`value="${fmt}"`), `Missing format option ${fmt}`);
    assert.match(js, new RegExp(`"${fmt}"`), `Missing format ${fmt} in app.js`);
  }
  // Autoplay checkbox must be off by default (no checked attribute)
  const chkTag = html.match(/<input[^>]*id="chkAutoplay"[^>]*>/i);
  assert.ok(chkTag, 'Missing #chkAutoplay input');
  assert.doesNotMatch(chkTag[0], /\bchecked\b/i, 'Autoplay must be off by default');
  // JS wires persisted autoplay + format + cover ABC download
  assert.match(js, /yss\.autoplay/);
  assert.match(js, /yss\.dlFormat/);
  assert.match(js, /\/api\/covers\/.*\/abc\?follow=/);
  assert.match(js, /\/abc\?dl=1/);
});
