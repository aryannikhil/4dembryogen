import fs from 'fs';
import path from 'path';

function getTree(dir, prefix = '', isLast = true) {
  let output = '';
  const basename = path.basename(dir);
  
  if (basename === 'node_modules' || basename === '.git') return output;

  output += prefix + (prefix ? (isLast ? '└── ' : '├── ') : '') + basename + '\n';
  
  try {
    const files = fs.readdirSync(dir);
    const validFiles = files.filter(f => !['node_modules', '.git'].includes(f));
    validFiles.sort();
    
    validFiles.forEach((file, index) => {
      const isLastFile = index === validFiles.length - 1;
      const fullPath = path.join(dir, file);
      const isDir = fs.statSync(fullPath).isDirectory();
      
      const newPrefix = prefix + (prefix ? (isLast ? '    ' : '│   ') : '');
      if (isDir) {
        output += getTree(fullPath, newPrefix, isLastFile);
      } else {
        output += newPrefix + (isLastFile ? '└── ' : '├── ') + file + '\n';
      }
    });
  } catch (e) {
    // ignore
  }
  return output;
}

const tree = getTree('d:/emgen-front/Embyrogen-Frontend');
fs.writeFileSync('d:/emgen-front/Embyrogen-Frontend/tree_utf8.txt', tree, 'utf8');
