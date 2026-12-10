// Compile one standard-JSON input with a given soljson build, through the solc-js wrapper
// (which translates standard JSON for pre-0.4.11 compilers that only have the legacy interface).
// usage: node compile.js <soljson.js> <input.json>   -> standard-JSON output on stdout
const fs = require('fs');
const wrapper = require('solc/wrapper');

const solc = wrapper(require(require('path').resolve(process.argv[2])));
const input = fs.readFileSync(process.argv[3], 'utf8');
process.stdout.write(solc.compile(input));
