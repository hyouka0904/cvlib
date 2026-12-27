// Writes src/answers.json: the answers this interface expects of every route, read from its own types. The server's tests
// hold each of their answers against it (tests/answers.py). Run it after changing a request or a type of an answer:
//   npm run answers            (npm run typecheck fails while the file is old)
import { existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import * as ts from "typescript/ast";
import { API, isBooleanLiteralType, isIntersectionType, isLiteralType, isTypeParameter, isUnionType, SymbolFlags } from "typescript/sync";

const web = join(dirname(fileURLToPath(import.meta.url)), ".."), lib = join(web, "src/lib"), file = join(web, "src/answers.json");
const contract = JSON.parse(readFileSync(join(web, "src/contract.json"), "utf8"));
const GAP = "\0"; // a value that is known only when the interface runs

const api = new API({ cwd: web });
const { checker, program } = api.createSnapshot({ openProjects: [join(web, "tsconfig.json")] }).getProjects()[0];
const sources = readdirSync(lib).filter((f) => f.endsWith(".ts") && !f.endsWith(".test.ts")).sort().map((f) => program.getSourceFile(join(lib, f)));

// ------------------------------------------------------------------ requests: method and route of a call
const values = new Map(sources.map((s) => [s, new Map()])); // const name = value, per file
for (const [source, names] of values) source.forEachChild((n) => {
  if (ts.isVariableStatement(n)) for (const d of n.declarationList.declarations) if (ts.isIdentifier(d.name)) names.set(d.name.text, d.initializer);
});
const http = values.get(sources.find((s) => s.fileName.endsWith("/http.ts")));
const lookup = (source, name) => values.get(source).get(name) ?? http.get(name);

let branch = "whenTrue"; // of a condition inside a path; every call is read with either one
/** A text with GAPs, ``{ method }`` for the options of a request, or undefined. */
function value(n, source, env) {
  if (!n) return undefined;
  if (ts.isStringLiteral(n) || ts.isNoSubstitutionTemplateLiteral(n)) return n.text;
  if (ts.isTemplateExpression(n)) return n.head.text + n.templateSpans.map((s) => { const v = value(s.expression, source, env); return (typeof v === "string" ? v : GAP) + s.literal.text; }).join("");
  if (ts.isBinaryExpression(n) && n.operatorToken.kind === ts.SyntaxKind.PlusToken) return [n.left, n.right].map((x) => { const v = value(x, source, env); return typeof v === "string" ? v : GAP; }).join("");
  if (ts.isIdentifier(n)) return env.has(n.text) ? env.get(n.text) : value(lookup(source, n.text), source, new Map());
  if (ts.isObjectLiteralExpression(n)) {
    const m = n.properties.find((p) => p.name?.text === "method"), spread = n.properties.find((p) => ts.isSpreadAssignment(p));
    if (!m) return spread ? value(spread.expression, source, env) : {};
    return { method: value(ts.isPropertyAssignment(m) ? m.initializer : m.name, source, env) };
  }
  if (ts.isConditionalExpression(n)) return value(n[branch], source, env);
  if (ts.isParenthesizedExpression(n)) return value(n.expression, source, env);
  if (ts.isCallExpression(n) && ts.isIdentifier(n.expression)) {
    const fn = lookup(source, n.expression.text);
    if (!fn || !ts.isArrowFunction(fn)) return undefined;
    const body = ts.isBlock(fn.body) ? fn.body.statements.find((s) => ts.isReturnStatement(s))?.expression : fn.body;
    return value(body, source, bind(fn, n, source, env));
  }
  return undefined;
}
const bind = (fn, call, source, env) => new Map(fn.parameters.map((p, i) => [p.name.text, value(call.arguments[i] ?? p.initializer, source, env)]));

/** ``GET /jobs/x`` of a call that ends in ``request``; undefined for any other call. */
function target(call, source, env = new Map()) {
  if (!ts.isIdentifier(call.expression)) return undefined;
  const name = call.expression.text;
  if (name === "request") {
    const path = value(call.arguments[0], source, env), init = value(call.arguments[1], source, env);
    if (typeof path !== "string") throw new Error(`${source.fileName}: cannot tell the path of ${call.getText()}`);
    return [(call.arguments[1] ? init?.method : undefined) ?? "GET", path.split("?")[0]];
  }
  const fn = lookup(source, name);
  return fn && ts.isArrowFunction(fn) && ts.isCallExpression(fn.body) ? target(fn.body, source, bind(fn, call, source, env)) : undefined;
}
const routes = Object.keys(contract.routes).map((key) => {
  const [method, path] = key.split(" "), parts = path.split(/(\{\w+\})/);
  const re = parts.map((p) => (p === "{name}" || p === "{ref}" ? ".+" : p.startsWith("{") ? "[^/]+" : p.replace(/\./g, "\\."))).join("");
  return { key, method, fixed: parts.filter((p) => !p.startsWith("{")).join("").length, re: new RegExp(`^${re}$`, "s") };
}).sort((a, b) => b.fixed - a.fixed);
function route([method, path], where) {
  const plain = path.replace(new RegExp(`([^/])${GAP}+$`), "$1"); // a gap at the end that follows a word is an optional "?…"
  const hit = routes.find((r) => r.method === method && r.re.test(plain));
  if (!hit) throw new Error(`${where}: the server has no ${method} ${plain.replaceAll(GAP, "…")}`);
  return hit.key;
}

// ------------------------------------------------------------------ types, as JSON Schema
const types = {}, names = new Map(); // a type with a name of its own is described once
function schema(type) {
  const alias = type.getAliasSymbol?.() ?? type.aliasSymbol, symbol = type.getSymbol?.() ?? type.symbol;
  const known = alias && !(alias.name in { Record: 1, Partial: 1, Omit: 1, Pick: 1 }) ? alias.name : symbol && symbol.flags & SymbolFlags.Interface && !/^(Array|ReadonlyArray)$/.test(symbol.name) ? symbol.name : null;
  if (!known || isLiteralType(type)) return describe(type);
  if (!names.has(type.id)) {
    let name = known;
    for (let i = 2; name in types; i++) name = `${known}${i}`;
    names.set(type.id, name);
    types[name] = null;
    types[name] = describe(type);
  }
  return { $ref: `#/types/${names.get(type.id)}` };
}
const PLAIN = { string: { type: "string" }, number: { type: "number" }, boolean: { type: "boolean" }, true: { const: true }, false: { const: false }, null: { type: "null" }, unknown: {}, any: {}, void: {}, undefined: {} };
function describe(type) {
  const text = checker.typeToString(type);
  if (Object.hasOwn(PLAIN, text)) return PLAIN[text];
  if (isBooleanLiteralType(type) || isLiteralType(type)) return { const: type.value };
  if (isUnionType(type)) {
    const parts = type.getTypes().filter((t) => checker.typeToString(t) !== "undefined");
    const literals = parts.filter((t) => isLiteralType(t) && !isBooleanLiteralType(t)).map((t) => t.value).sort();
    const rest = parts.filter((t) => !isLiteralType(t) || isBooleanLiteralType(t));
    const flags = rest.filter((t) => /^(true|false)$/.test(checker.typeToString(t)));
    const out = rest.filter((t) => flags.length < 2 || !flags.includes(t)).map(schema);
    if (flags.length === 2) out.push({ type: "boolean" });
    if (literals.length) out.push({ enum: literals });
    return out.length === 1 ? out[0] : { anyOf: out };
  }
  if (checker.isTupleType(type)) {
    const items = checker.getTypeArguments(type).map(schema), flags = type.getTarget().elementFlags;
    if (flags.some((f) => f !== 1)) return { type: "array" }; // optional or rest elements: not looked into
    return { type: "array", prefixItems: items, minItems: items.length, maxItems: items.length };
  }
  if (checker.isArrayType(type)) return { type: "array", items: schema(checker.getTypeArguments(type)[0]) };
  if (isTypeParameter(type)) throw new Error(`an open type: ${text}`);
  const properties = {}, required = [];
  for (const p of checker.getPropertiesOfType(type)) {
    properties[p.name] = schema(checker.getTypeOfSymbol(p));
    if (!(p.flags & SymbolFlags.Optional)) required.push(p.name);
  }
  const index = checker.getIndexInfosOfType(type)[0];
  return { type: "object", ...(Object.keys(properties).length ? { properties } : {}), ...(required.length ? { required } : {}), ...(index ? { additionalProperties: schema(index.valueType) } : {}) };
}

// ------------------------------------------------------------------ all calls
const answers = {}, untyped = [];
for (const source of sources) {
  const visit = (n) => {
    if (ts.isCallExpression(n) && n.typeArguments?.length === 1) {
      const type = checker.getTypeFromTypeNode(n.typeArguments[0]);
      const keys = new Set();
      if (!isTypeParameter(type)) for (branch of ["whenTrue", "whenFalse"]) { // T: the inside of a helper like ``post``
        const to = target(n, source);
        if (to) keys.add(route(to, `${source.fileName.slice(web.length)}: ${n.getText().slice(0, 80)}`));
      }
      for (const key of keys) {
        const what = schema(type);
        if (!Object.keys(what).length) untyped.push(key);
        else if (!(answers[key] ??= []).some((x) => JSON.stringify(x) === JSON.stringify(what))) answers[key].push(what);
      }
    }
    n.forEachChild(visit);
  };
  source.forEachChild(visit);
}
api.close();

const sorted = (o) => Object.fromEntries(Object.keys(o).sort().map((k) => [k, o[k]]));
const row = (o) => Object.entries(sorted(o)).map(([k, v]) => `  ${JSON.stringify(k)}: ${JSON.stringify(v)}`).join(",\n");
const text = `{\n "answers": {\n${row(answers)}\n },\n "types": {\n${row(types)}\n }\n}\n`;
if (process.argv.includes("--check")) {
  if (!existsSync(file) || readFileSync(file, "utf8") !== text) { console.error("src/answers.json is old: run `npm run answers`, then `pytest tests/test_contract.py`"); process.exit(1); }
} else {
  writeFileSync(file, text);
  console.log(`src/answers.json: ${Object.keys(answers).length} routes, ${Object.keys(types).length} types; without a type: ${untyped.join(", ")}`);
}
