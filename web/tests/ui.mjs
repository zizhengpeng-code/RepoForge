import { chromium } from 'playwright-core'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { createHash } from 'node:crypto'

const url = new URL('../dist/index.html', import.meta.url)
const html = readFileSync(url, 'utf8')
assert(!/\/Users\/|chosen_patch|rejected_patch|<script[^>]*\bsrc=/.test(html))
const browser = await chromium.launch(
  process.env.CHROME_PATH ? { executablePath: process.env.CHROME_PATH } : { channel: 'chrome' },
)
const errors = []
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } })
page.on('pageerror', (e) => errors.push(e.message))
page.on('request', (req) => {
  if (/^https?:/.test(req.url())) errors.push(req.url())
})
page.setDefaultTimeout(5000)
const button = (name) => page.getByRole('button', { name, exact: true })
const title = async (text) =>
  assert((await page.locator('.inspect-title').innerText()).includes(text), text)
const opacities = () => page.locator('.route').evaluateAll((nodes) => nodes.map((n) => +n.style.opacity))
const frame = () =>
  page
    .locator('canvas')
    .evaluate((c) => c.toDataURL())
    .then((s) => createHash('sha256').update(s).digest('hex'))
// 在实际 HTML 中读取主题色。仅核对常态元素，不把悬停时主动淡出的元素计入。
async function checkPalette() {
  const metrics = await page.evaluate(() => {
    const ctx = document.createElement('canvas').getContext('2d')
    function luminance(color) {
      ctx.fillStyle = color
      ctx.fillRect(0, 0, 1, 1)
      const bytes = ctx.getImageData(0, 0, 1, 1).data
      return [0.2126, 0.7152, 0.0722].reduce((sum, weight, i) => {
        const c = bytes[i] / 255
        return sum + weight * (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4)
      }, 0.05)
    }
    const paper = getComputedStyle(document.querySelector('.map')).backgroundColor
    const contrast = (a, b) => {
      const x = luminance(a),
        y = luminance(b)
      return Math.max(x, y) / Math.min(x, y)
    }
    const tracks = [...document.querySelectorAll('.route')].map(
      (el) => getComputedStyle(el.querySelector('path[stroke-linejoin]')).stroke,
    )
    const filters = [...document.querySelectorAll('.filters button:not(:first-child) svg')].map(
      (el) => getComputedStyle(el).color,
    )
    const labels = [
      ...document.querySelectorAll('.route-label span,.reading,.stage-name,.stop-copy strong'),
    ].map((el) => getComputedStyle(el).color)
    return {
      tracks,
      filters,
      marks: Math.min(...tracks.map((c) => contrast(c, paper))),
      text: Math.min(...labels.map((c) => contrast(c, paper))),
    }
  })
  assert.equal(new Set(metrics.tracks).size, 5)
  assert.deepEqual(metrics.filters, metrics.tracks)
  assert(metrics.marks >= 3 && metrics.text >= 4.5, JSON.stringify(metrics))
  console.log('常态连线与图中文字的最低对比度', metrics.marks.toFixed(2), metrics.text.toFixed(2))
}
try {
  await page.goto(url.href)
  await page.evaluate(() => document.fonts.ready)
  assert.equal(await page.locator('.station').count(), 7)
  assert.equal(await page.locator('.route-label').count(), 4)
  const noCodes = async () => {
    const labels = await page
      .locator('[aria-label]')
      .evaluateAll((nodes) => nodes.map((el) => el.getAttribute('aria-label')).join(' '))
    assert.doesNotMatch(
      (await page.locator('body').innerText()) + ' ' + labels,
      /\b(?:M1|F[1-4]|S[0-4]|IN|OUT)\b|飞轮[①②③④]|线网|正向主干/,
    )
  }
  await noCodes()
  await checkPalette()
  assert(
    await page
      .locator('.brand img')
      .evaluate((el) => el.naturalWidth > 0 && el.src.startsWith('data:image/svg+xml')),
  )
  assert(await page.locator('link[rel=icon]').evaluate((el) => el.href.startsWith('data:image/svg+xml')))
  assert.deepEqual(await page.locator('.stage-name').allTextContents(), [
    '',
    'Stage 0',
    'Stage 1',
    'Stage 2',
    'Stage 3',
    'Stage 4',
    '',
  ])
  await title('协同进化')
  await page.locator('[data-station=S2]').hover()
  assert.deepEqual(await opacities(), [1, 1, 0.15, 0.15, 0.15])
  await page.locator('[data-loop=transfer]').hover()
  assert.deepEqual(await opacities(), [0.15, 0.15, 0.15, 0.15, 1])
  await page.mouse.move(1, 1)
  assert.deepEqual(await opacities(), [1, 1, 1, 1, 1])
  const stationNames = [
    '输入源',
    '仓库体检',
    '挖掘与消融',
    '脱敏与冻结',
    '断网评测',
    '协同进化',
    '标准化交付物',
  ]
  for (const [i, name] of stationNames.entries()) {
    await page.locator('.station').nth(i).click()
    await title(name)
  }
  for (const [i, name] of [
    '任务构建',
    '验证器抗作弊进化',
    'DPO 难负例沉淀',
    '弱项定向挖题',
    '跨任务经验迁移',
  ].entries()) {
    await page
      .locator('.filters button')
      .nth(i + 1)
      .click()
    await title(name)
    assert.deepEqual(
      await opacities(),
      Array.from({ length: 5 }, (_, j) => (i === j ? 1 : 0.15)),
    )
    await noCodes()
    if (i) {
      const tone = await page
        .locator('.route')
        .nth(i)
        .evaluate((el) => getComputedStyle(el).color)
      const stops = await page
        .locator('.station:not(.dim) .stop')
        .evaluateAll((els) => els.map((el) => getComputedStyle(el).borderTopColor))
      assert.deepEqual(stops, [tone, tone])
      assert.equal(
        await page.locator('.scope span').evaluate((el) => getComputedStyle(el).borderTopColor),
        tone,
      )
    }
    assert.equal(await page.locator('.badge.waiting').count(), +(i > 2))
    if (i)
      await page
        .locator('.route-label')
        .nth(i - 1)
        .click()
  }
  await button('全部流程').click()
  assert.deepEqual(await opacities(), [1, 1, 1, 1, 1])
  console.log('通过 · 七个环节、四个飞轮、悬停、点击、证据状态')
  await button('切换暗色').click()
  assert.equal(
    await page.locator('.map').evaluate((el) => getComputedStyle(el).backgroundColor),
    'rgb(17, 23, 34)',
  )
  await checkPalette()
  await button('切换亮色').click()
  await button('暂停').click()
  const first = await frame()
  await page.waitForTimeout(200)
  assert.equal(first, await frame())
  await button('继续').click()
  await page.waitForTimeout(280)
  assert.notEqual(first, await frame())
  await button('放大').click()
  assert.equal(await button('重置视图').innerText(), '125%')
  await button('重置视图').click()
  assert(await button('缩小').isDisabled())
  await button('全屏流程图').click()
  await page.locator('[data-station=S1]').click()
  await title('挖掘与消融')
  await button('收起详情').click()
  await page.keyboard.press('Escape')
  await button('全屏流程图').waitFor()
  await button('流水线说明').click()
  await noCodes()
  await button('关闭').click()
  await page.keyboard.press('ArrowRight')
  await title('脱敏与冻结')
  await page.locator('.evidence-link').click()
  const task = page.getByLabel('选择任务')
  assert.equal(await task.inputValue(), '2956')
  assert.equal(await page.locator('.trial').count(), 0)
  await task.selectOption('6096')
  assert((await page.locator('.case-grid').innerText()).includes('+87.5%'))
  await page.locator('summary').click()
  assert((await page.locator('pre').innerText()).includes('allow_internet = false'))
  await task.selectOption('11022')
  assert.equal(await page.locator('tbody tr').count(), 8)
  for (const [idx, escape] of ['100%', '50%', '0%'].entries()) {
    await button('Round ' + idx).click()
    assert.equal(await page.locator('.round-data b').first().innerText(), escape)
  }
  await page.getByRole('slider').press('ArrowLeft')
  assert.equal(await page.locator('.round-data b').first().innerText(), '50%')
  await button('协同经验库').click()
  const count = () => page.locator('article').count()
  assert.equal(await count(), 5)
  await page.getByRole('checkbox').check()
  assert.equal(await count(), 3)
  await button('L3').click()
  assert.equal(await count(), 1)
  await page.getByRole('searchbox').fill('未匹配')
  assert.equal(await count(), 0)
  await button('清除筛选').click()
  assert.equal(await count(), 3)
  await button('流水线总览').click()
  console.log('通过 · 主题、暂停与继续、缩放、全屏、快捷键、三道题、滑块、经验库')
  const auto = page.getByRole('switch')
  const timestamp = () => page.locator('time').innerText()
  const start = await timestamp()
  await auto.click()
  await title('输入源')
  await page.waitForFunction(
    () => document.querySelector('.inspect-title').innerText.includes('仓库体检'),
    null,
    { timeout: 9000 },
  )
  assert.notEqual(start, await timestamp())
  await button('暂停').click()
  const stopped = await timestamp()
  await page.waitForTimeout(6200)
  await title('仓库体检')
  assert.equal(stopped, await timestamp())
  await button('全部流程').click()
  assert.equal(await auto.getAttribute('aria-checked'), 'false')
  console.log('通过 · 巡检、历史事件滚动及暂停')
  for (const w of [
    320, 350, 371, 375, 390, 660, 661, 768, 839, 840, 920, 1024, 1080, 1110, 1190, 1191, 1280, 1366,
    1440, 1600, 1920,
  ]) {
    await page.setViewportSize({ width: w, height: 800 })
    await page.waitForTimeout(100)
    const ok = await page.evaluate(() => {
      const rects = [
        ...document.querySelectorAll(
          '.station .stop-copy,.map-title,.route-label,.legend,.map-tools,.brand span,.actions .icon-button,nav button,.filters button,.playback button',
        ),
      ].map((el) => el.getBoundingClientRect())
      const grid = [...document.querySelectorAll('.hit')].every((path) => {
        const numbers = path
          .getAttribute('d')
          .match(/[-.0-9]+/g)
          .map(Number)
        for (let i = 2; i < numbers.length; i += 2) {
          const dx = Math.abs(numbers[i] - numbers[i - 2]),
            dy = Math.abs(numbers[i + 1] - numbers[i - 1])
          if (dx && dy && Math.abs(dx - dy) > 1e-5) return false
        }
        return true
      })
      const overlap = rects.some((a, i) =>
        rects
          .slice(i + 1)
          .some((b) => a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top),
      )
      return (
        grid &&
        !overlap &&
        document.documentElement.scrollWidth <= window.innerWidth &&
        rects.every((r) => r.right <= window.innerWidth + 1 && r.left >= -1)
      )
    })
    assert(ok, '标签重叠或超界 ' + w)
  }
  await page.setViewportSize({ width: 390, height: 844 })
  await page.locator('[data-station=S3]').click()
  await title('断网评测')
  await button('收起详情').click()
  await page.locator('[data-loop=transfer]').click()
  await page.locator('.evidence-link').click()
  assert.equal(await count(), 5)
  await page.emulateMedia({ reducedMotion: 'reduce' })
  await page.reload()
  await button('继续').waitFor()
  assert.deepEqual(errors, [])
  console.log('通过 · 21 种宽度、手机检视与联动、减少动态效果、离线加载')
} finally {
  await browser.close()
}
