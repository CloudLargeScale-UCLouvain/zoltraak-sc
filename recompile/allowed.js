// For each contract, the release versions that satisfy every pragma range it has.
// usage: node allowed.js <in.json>   in = {versions: [...], contracts: {key: [range, ...]}}
// out (stdout) = {key: {versions: [...], bad: [ranges semver could not parse]}}
const fs = require('fs');
const semver = require('semver');

const inp = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const out = {};
for (const [key, ranges] of Object.entries(inp.contracts)) {
  const bad = ranges.filter((r) => semver.validRange(r) === null);
  const ok = ranges.filter((r) => semver.validRange(r) !== null);
  out[key] = { versions: inp.versions.filter((v) => ok.every((r) => semver.satisfies(v, r))), bad };
}
process.stdout.write(JSON.stringify(out));
