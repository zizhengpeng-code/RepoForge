import { readFileSync, writeFileSync } from 'node:fs'

// 离线 HTML 可单独分发，将内联代码、图标和字体的许可声明一并带上。
const packages = [
  'react',
  'react-dom',
  'scheduler',
  'lucide-react',
  'tailwindcss',
  '@fontsource-variable/jetbrains-mono',
]
const notices = packages
  .map((name) => name + '\n' + readFileSync('node_modules/' + name + '/LICENSE', 'utf8'))
  .join('\n')
const file = 'dist/index.html'
writeFileSync(
  file,
  readFileSync(file, 'utf8') + '\n<!--\n' + notices.replaceAll('--', '- -') + '\n-->\n',
)
