import { useEffect, useState } from 'react'
import { CheckCircle2, KeyRound, Save, ShieldCheck, X } from 'lucide-react'

interface EnvSettings {
  envPath: string
  llmBaseUrl: string
  llmApiMode: 'chat' | 'responses'
  modelStrong: string
  modelCheap: string
  modelFlash: string
  githubProxy: string
  bypassLlmProxy: boolean
  llmKeyConfigured: boolean
  githubTokenConfigured: boolean
  detectedProxy: string
}

const PRESETS = [
  {
    id: 'openai',
    name: 'OpenAI',
    baseUrl: 'https://api.openai.com/v1',
    strong: 'gpt-4.1',
    cheap: 'gpt-4.1-mini',
    flash: 'gpt-4.1-nano',
  },
  {
    id: 'deepseek',
    name: 'DeepSeek',
    baseUrl: 'https://api.deepseek.com/v1',
    strong: 'deepseek-reasoner',
    cheap: 'deepseek-chat',
    flash: 'deepseek-chat',
  },
  {
    id: 'qwen',
    name: '通义千问',
    baseUrl: 'https://dashscope.aliyuncs.com/compatible-mode/v1',
    strong: 'qwen3-coder-plus',
    cheap: 'qwen-plus',
    flash: 'qwen-turbo',
  },
  {
    id: 'openrouter',
    name: 'OpenRouter',
    baseUrl: 'https://openrouter.ai/api/v1',
    strong: 'anthropic/claude-sonnet-4',
    cheap: 'openai/gpt-4.1-mini',
    flash: 'google/gemini-2.5-flash',
  },
  {
    id: 'ollama',
    name: '本地 Ollama',
    baseUrl: 'http://localhost:11434/v1',
    strong: 'qwen2.5-coder:32b',
    cheap: 'qwen2.5-coder:14b',
    flash: 'qwen2.5-coder:7b',
  },
] as const

const isHttpMode = () => typeof window !== 'undefined' && window.location.protocol.startsWith('http')

export function EnvModal({
  close,
  onSaved,
}: {
  close: () => void
  onSaved?: () => void
}) {
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [savedOk, setSavedOk] = useState(false)

  const [llmBaseUrl, setLlmBaseUrl] = useState('')
  const [llmApiMode, setLlmApiMode] = useState<'chat' | 'responses'>('chat')
  const [modelStrong, setModelStrong] = useState('')
  const [modelCheap, setModelCheap] = useState('')
  const [modelFlash, setModelFlash] = useState('')
  const [llmApiKey, setLlmApiKey] = useState('')
  const [githubToken, setGithubToken] = useState('')
  const [githubProxy, setGithubProxy] = useState('')
  const [bypassLlmProxy, setBypassLlmProxy] = useState(false)
  const [llmKeyConfigured, setLlmKeyConfigured] = useState(false)
  const [githubTokenConfigured, setGithubTokenConfigured] = useState(false)
  const [detectedProxy, setDetectedProxy] = useState('')

  useEffect(() => {
    let active = true
    async function load() {
      if (!isHttpMode()) {
        setLoading(false)
        setError('当前是静态预览模式，请双击启动脚本打开本地工作台后再保存环境配置。')
        return
      }
      try {
        const res = await fetch('/api/env', { cache: 'no-store' })
        if (!res.ok) throw new Error('读取本地环境配置失败')
        const data = (await res.json()) as EnvSettings
        if (!active) return
        setLlmBaseUrl(data.llmBaseUrl || '')
        setLlmApiMode(data.llmApiMode === 'responses' ? 'responses' : 'chat')
        setModelStrong(data.modelStrong || '')
        setModelCheap(data.modelCheap || '')
        setModelFlash(data.modelFlash || '')
        setGithubProxy(data.githubProxy || '')
        setBypassLlmProxy(Boolean(data.bypassLlmProxy))
        setLlmKeyConfigured(Boolean(data.llmKeyConfigured))
        setGithubTokenConfigured(Boolean(data.githubTokenConfigured))
        setDetectedProxy(data.detectedProxy || '')
      } catch (e) {
        if (active) setError(String(e))
      } finally {
        if (active) setLoading(false)
      }
    }
    load()
    return () => {
      active = false
    }
  }, [])

  function applyPreset(p: (typeof PRESETS)[number]) {
    setLlmBaseUrl(p.baseUrl)
    setModelStrong(p.strong)
    setModelCheap(p.cheap)
    setModelFlash(p.flash)
    setSavedOk(false)
  }

  async function handleSave() {
    setError(null)
    setSavedOk(false)
    if (!isHttpMode()) {
      setError('离线预览模式无法写入 .env，请通过本地服务打开。')
      return
    }
    setSaving(true)
    try {
      const res = await fetch('/api/env', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          llmBaseUrl,
          llmApiMode,
          modelStrong,
          modelCheap,
          modelFlash,
          llmApiKey,
          githubToken,
          githubProxy,
          bypassLlmProxy,
        }),
      })
      const data = await res.json()
      if (!res.ok) {
        setError(data.error || '保存失败')
        return
      }
      if (data.env) {
        setLlmKeyConfigured(Boolean(data.env.llmKeyConfigured))
        setGithubTokenConfigured(Boolean(data.env.githubTokenConfigured))
      }
      setLlmApiKey('')
      setGithubToken('')
      setSavedOk(true)
      onSaved?.()
    } catch (e) {
      setError(String(e))
    } finally {
      setSaving(false)
    }
  }

  return (
    <div
      className="env-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="环境配置"
      onClick={close}
    >
      <div className="env-modal" onClick={(e) => e.stopPropagation()}>
        <div className="env-modal-head flex items-center justify-between">
          <div className="flex items-center gap-2">
            <KeyRound size={18} />
            <div>
              <h2>环境与模型配置</h2>
              <p>只保存在本机 `.env`（0600 权限），密钥不会回显也不会上传</p>
            </div>
          </div>
          <button type="button" className="icon-button" aria-label="关闭" onClick={close}>
            <X size={18} />
          </button>
        </div>

        {loading ? (
          <div className="p-6 text-[13px] text-[var(--muted)]">正在读取本机环境...</div>
        ) : (
          <div className="env-modal-body">
            <div className="env-section">
              <div className="env-section-title">1. 模型服务商（点一下自动填好地址和默认模型）</div>
              <div className="repo-preset-chips">
                {PRESETS.map((p) => (
                  <button key={p.id} type="button" onClick={() => applyPreset(p)}>
                    {p.name}
                  </button>
                ))}
              </div>
            </div>

            <div className="env-grid">
              <label>
                <span>
                  大模型 API Key{' '}
                  <b className={llmKeyConfigured ? 'env-tag ok' : 'env-tag warn'}>
                    {llmKeyConfigured ? '已配置' : '未配置'}
                  </b>
                </span>
                <input
                  type="password"
                  value={llmApiKey}
                  onChange={(e) => setLlmApiKey(e.target.value)}
                  placeholder={llmKeyConfigured ? '已保存（留空则保持不变，输入可覆盖）' : '粘贴 sk-... 密钥'}
                  className="mono"
                  autoComplete="off"
                />
              </label>

              <label>
                <span>接口地址（Base URL）</span>
                <input
                  type="text"
                  value={llmBaseUrl}
                  onChange={(e) => setLlmBaseUrl(e.target.value)}
                  placeholder="https://api.openai.com/v1"
                  className="mono"
                />
              </label>

              <div className="run-two-col">
                <label>
                  <span>强模型（解题 / 审查）</span>
                  <input
                    type="text"
                    value={modelStrong}
                    onChange={(e) => setModelStrong(e.target.value)}
                    placeholder="如 gpt-4.1 / deepseek-reasoner"
                    className="mono"
                  />
                </label>
                <label>
                  <span>轻量模型（初筛 / 生成）</span>
                  <input
                    type="text"
                    value={modelCheap}
                    onChange={(e) => setModelCheap(e.target.value)}
                    placeholder="如 gpt-4.1-mini / deepseek-chat"
                    className="mono"
                  />
                </label>
              </div>

              <div className="run-two-col">
                <label>
                  <span>极速模型（可选）</span>
                  <input
                    type="text"
                    value={modelFlash}
                    onChange={(e) => setModelFlash(e.target.value)}
                    placeholder="留空默认跟随轻量模型"
                    className="mono"
                  />
                </label>
                <label>
                  <span>接口协议</span>
                  <select
                    value={llmApiMode}
                    onChange={(e) => setLlmApiMode(e.target.value === 'responses' ? 'responses' : 'chat')}
                    className="mono"
                  >
                    <option value="chat">chat（OpenAI 兼容，通用）</option>
                    <option value="responses">responses（新版 Responses API）</option>
                  </select>
                </label>
              </div>
            </div>

            <div className="env-divider" />

            <div className="env-grid">
              <div className="env-section-title">2. GitHub 与网络代理</div>
              <label>
                <span>
                  GitHub Token{' '}
                  <b className={githubTokenConfigured ? 'env-tag ok' : 'env-tag warn'}>
                    {githubTokenConfigured ? '已配置' : '未配置'}
                  </b>
                </span>
                <input
                  type="password"
                  value={githubToken}
                  onChange={(e) => setGithubToken(e.target.value)}
                  placeholder={githubTokenConfigured ? '已保存（留空保持不变）' : '可选，防 GitHub 限流（ghp_...）'}
                  className="mono"
                  autoComplete="off"
                />
              </label>

              <label>
                <span className="flex items-center justify-between gap-2">
                  <span>GitHub 代理地址（拉取外部仓用）</span>
                  {detectedProxy && (
                    <button
                      type="button"
                      className="env-detect-btn mono"
                      onClick={() => setGithubProxy(detectedProxy)}
                    >
                      自动填入本机代理 ({detectedProxy.replace('http://', '')})
                    </button>
                  )}
                </span>
                <input
                  type="text"
                  value={githubProxy}
                  onChange={(e) => setGithubProxy(e.target.value)}
                  placeholder="例如 http://127.0.0.1:7890（直连留空）"
                  className="mono"
                />
              </label>

              <label className="run-checkbox flex items-center">
                <input
                  type="checkbox"
                  checked={bypassLlmProxy}
                  onChange={(e) => setBypassLlmProxy(e.target.checked)}
                />
                <span>访问内网大模型网关时跳过代理（REPOFORGE_LLM_BYPASS_PROXY=1）</span>
              </label>
            </div>

            {error && <p className="run-error">{error}</p>}
            {savedOk && (
              <div className="env-saved-banner flex items-center gap-2">
                <CheckCircle2 size={15} />
                <span>已写入本机 `.env` 并刷新体检状态，现在可以直接跑流水线了！</span>
              </div>
            )}
          </div>
        )}

        <div className="env-modal-foot flex items-center justify-between gap-3">
          <span className="inline-flex items-center gap-1.5 text-[12px] text-[var(--muted)]">
            <ShieldCheck size={14} />
            仅限本机访问，密钥已脱敏保护
          </span>
          <div className="flex items-center gap-2">
            <button type="button" className="run-stop-btn" onClick={close}>
              关闭
            </button>
            <button
              type="button"
              className="run-primary-btn inline-flex items-center"
              disabled={saving || loading}
              onClick={handleSave}
            >
              <Save size={14} />
              {saving ? '保存中...' : '保存到本机 .env'}
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}
