// node --test serve/web_tests/modern.test.js
"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const source = name => fs.readFileSync(path.join(__dirname, "..", "web", name + ".js"), "utf8");
// Browser modules, including on Node versions which default .js to CommonJS.
const load = name => import("data:text/javascript;base64," + Buffer.from(source(name)).toString("base64"));

function appearance(query, saved, blocked = false) {
  const root = {dataset:{}};
  const document = {documentElement:root, createElement:() => ({}), head:{append:link => { root.sheet = link.href; }},
    currentScript:{src:"http://localhost/prefix/web/appearance.js", hasAttribute:() => false}};
  const localStorage = {getItem:key => {
    if (blocked) throw Error("No storage");
    return saved[key];
  }, setItem:(key,value) => { saved[key] = value; }};
  vm.runInNewContext(source("appearance"), {URL, URLSearchParams, location:{search:query}, document, localStorage});
  return root;
}

test("classic remains the default and only an explicit UI selection persists", () => {
  const saved = {};
  assert.equal(appearance("",saved).dataset.ui,"classic");
  assert.equal(appearance("?ui=modern",saved).sheet,"http://localhost/prefix/web/modern.css");
  assert.equal(appearance("?ui=unknown",saved).dataset.ui,"modern");
  assert.equal(appearance("?ui=classic",saved).dataset.ui,"classic");
  assert.equal(appearance("",saved).dataset.ui,"classic");
  assert.equal(appearance("?ui=modern",saved,true).dataset.ui,"modern");
});

test("config values retain their types, including false, zero and default", async () => {
  const {readField} = await load("modern-settings");
  const count = {kind:"count",options:[[2,"2 at once"],[3,"3 at once"]]};
  assert.equal(readField(count,"0"),2);
  assert.equal(readField(count,"1"),3);
  assert.equal(readField(count,""),null);
  assert.equal(readField({kind:"bool"},"1"),false);
  assert.equal(readField({kind:"enum",choices:["0","1"]},"0"),"0");
  assert.equal(readField({kind:"number",min:0},"0"),0);
  assert.equal(readField({kind:"text"},"6-9"),"6-9");
  assert.equal(readField({kind:"names"}," alpha, beta "),"alpha, beta");
});

test("numeric controls reject invalid values without changing zero to default", async () => {
  const {readField} = await load("modern-settings");
  const field = {kind:"number",min:0,min_open:true,whole:true};
  for (const text of ["0","-1","1.25","Infinity","foo"]) assert.throws(() => readField(field,text));
  assert.equal(readField(field,""),null);
  assert.equal(readField(field,"2"),2);
});

test("chart windows align to the newest sample and preserve gaps", async () => {
  const {points,ceiling} = await load("modern-monitor");
  assert.deepEqual(points([],60),[]);
  assert.deepEqual(points([20,null,0,9],3),[{age:2,value:null},{age:1,value:0},{age:0,value:9}]);
  assert.deepEqual(points([42],60),[{age:0,value:42}]);
  for (const n of [0,0.2,23,100,107,7024,20000]) assert.ok(ceiling(n) >= n);
});

test("code tokens refer to the unchanged source and have bounded work", async () => {
  const {tokens} = await load("modern-code");
  const code = 'print("<b>test</b>", 42) # comment';
  const parts = tokens(code,"Python");
  assert.deepEqual(parts.map(p => p.kind),["keyword","string","number","comment"]);
  for (const p of parts) assert.equal(code.slice(p.start,p.start+p.text.length),p.text);
  assert.deepEqual(tokens(code,"text"),[]);
  assert.deepEqual(tokens("1 ".repeat(50000),"js"),[]);
});

test("sparklines separate unavailable samples from a measured zero", async () => {
  const {sparkPaths} = await load("modern-monitor");
  const paths = sparkPaths([0,24,null,42,45],100);
  assert.equal(paths.line.match(/M/g).length,2);
  assert.equal(paths.area.match(/Z/g).length,2);
  assert.equal(sparkPaths([null,null],100).line,"");
});

test("fresh modern sessions use ChatGPT and keep a saved palette", () => {
  assert.equal(appearance("?ui=modern",{}).dataset.palette,"chatgpt");
  for (const id of ["chatgpt","claude","vscode","onedark"]) {
    assert.equal(appearance("?ui=modern",{"strata.palette":id}).dataset.palette,id);
  }
});

test("quick effort persists only local sampling and invalidates stale draft reads", () => {
  const calls = [];
  let draft = "existing question";
  const env = {
    settings:{thinking:"high",temperature:0.6}, warmKey:"previous",
    store:{set:(key,value) => calls.push([key,value.thinking])},
    cancelWarm:() => calls.push("cancel"), scheduleWarm:ms => calls.push(ms),
    $:id => { assert.equal(id,"input"); return {value:draft}; }
  };
  vm.runInNewContext(source("modern-chat").replaceAll("export function","function"),env);
  env.setChatEffort("high");
  assert.deepEqual(calls,[]);
  env.setChatEffort("medium");
  assert.equal(env.warmKey,null);
  assert.deepEqual(calls,[["sampling","medium"],"cancel",300]);
  draft = " ";
  calls.length = 0;
  env.setChatEffort("none");
  assert.deepEqual(calls,[["sampling","none"],"cancel"]);
  assert.deepEqual(env.settings,{thinking:"none",temperature:0.6});
});

test("the trefoil fits the canvas and is reshaded without changing its shape", async () => {
  const {sculpture,shade} = await load("modern-art");
  const size = 110;
  const mesh = sculpture(size);
  const a = new Uint8ClampedArray(mesh.length), b = new Uint8ClampedArray(mesh.length);
  shade(mesh,a,[[40,99,240],[102,238,240],[25,152,245]]);
  shade(mesh,b,[[220,90,35],[250,184,80],[235,45,68]]);
  assert.notDeepEqual(a,b);
  let covered = 0;
  for (let i=0; i<size*size; i++) {
    assert.equal(a[i*4+3],b[i*4+3]);
    if (a[i*4+3]) {
      covered++;
      assert.ok(i%size && i%size !== size-1 && i >= size && i < size*(size-1));
    }
  }
  assert.ok(covered > size*size*.25);
});
