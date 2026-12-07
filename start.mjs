import { spawn } from 'node:child_process';
import { createServer } from 'node:net';
import { fileURLToPath } from 'node:url';
import { createInterface } from 'node:readline';

const root = fileURLToPath(new URL('.', import.meta.url));
const python = fileURLToPath(new URL(
  process.platform === 'win32' ? './.venv/Scripts/python.exe' : './.venv/bin/python',
  import.meta.url,
));
const host = '127.0.0.1';
const children = [];
let stopping = false;
const preferredFrontendPort = 5188;

function availablePort(port) {
  return new Promise((resolve, reject) => {
    const probe = createServer();
    probe.once('error', error => {
      if (port && ['EADDRINUSE', 'EACCES'].includes(error.code)) {
        resolve(availablePort(0));
      } else {
        reject(error);
      }
    });
    probe.listen(port, host, () => {
      const selected = probe.address().port;
      probe.close(error => error ? reject(error) : resolve(selected));
    });
  });
}

const frontendPort = await availablePort(preferredFrontendPort);
const env = {
  ...process.env,
  RETINACARE_FRONTEND_ORIGIN: `http://${host}:${frontendPort}`,
};

function stop(code) {
  if (stopping) return;
  stopping = true;
  process.exitCode = code;
  for (const child of children) child.kill();
}

function launch(name, command, args, stdio = 'inherit', childEnv = env) {
  const child = spawn(command, args, { cwd: root, env: childEnv, stdio });
  children.push(child);
  child.once('error', error => {
    console.error(`${name} could not start. ${error.message}`);
    stop(1);
  });
  child.once('exit', code => stop(code ?? 1));
  return child;
}

process.on('SIGINT', () => stop(0));
process.on('SIGTERM', () => stop(0));

const backend = launch('Backend', python, [
  '-m', 'uvicorn', 'backend.main:app', '--host', host, '--port', '0', '--no-access-log',
], ['inherit', 'inherit', 'pipe']);

let frontendStarted = false;
createInterface({ input: backend.stderr }).on('line', line => {
  console.error(line);
  const match = line.match(/Uvicorn running on .*http:\/\/127\.0\.0\.1:(\d+)/);
  if (stopping || frontendStarted || !match) return;
  frontendStarted = true;
  launch('Frontend', process.execPath, [
    'node_modules/vite/bin/vite.js', '--host', host, '--port', frontendPort, '--strictPort',
  ], 'inherit', { ...env, RETINACARE_API_TARGET: `http://${host}:${match[1]}` });
});
