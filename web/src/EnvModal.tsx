import { useEffect, useState } from 'react'
import { CheckCircle2, KeyRound, Plus, RefreshCw, Save, ShieldCheck, X } from 'lucide-react'

interface EnvSettings {
  envPath: string
  llmBaseUrl: string
  llmApiMode: 'chat' | 'responses'
  modelStrong: string
  modelCheap: string
  modelFlash: string
  cheapBaseUrl: string
  cheapApiMode: 'chat' | 'responses'
  githubProxy: string
  bypassLlmProxy: boolean
  llmKeyConfigured: boolean
  cheapKeyConfigured: boolean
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
    models: ['gpt-4.1', 'gpt-4.1-mini', 'gpt-4.1-nano', 'o3', 'o4-mini', 'gpt-4o', 'gpt-4o-mini'],
  },
  {
    id: 'deepseek',
    name: 'DeepSeek',
    baseUrl: 'https://api.deepseek.com/v1',
    strong: 'deepseek-reasoner',
    cheap: 'deepseek-chat',
    flash: 'deepseek-chat',
    models: ['deepseek-reasoner', 'deepseek-chat'],
  },
  {
    id: 'qwen',
    name: '通义千问',
    baseUrl: 'https://dashscope.aliyuncs.com/compatible-mode/v1',
    strong: 'qwen3-coder-plus',
    cheap: 'qwen-plus',
    flash: 'qwen-turbo',
    models: ['qwen3-coder-plus', 'qwen3-max', 'qwen-max', 'qwen-plus', 'qwen-turbo'],
  },
  {
    id: 'openrouter',
    name: 'OpenRouter',
    baseUrl: 'https://openrouter.ai/api/v1',
    strong: 'anthropic/claude-sonnet-4',
    cheap: 'openai/gpt-4.1-mini',
    flash: 'google/gemini-2.5-flash',
    models: [
      'anthropic/claude-sonnet-4',
      'anthropic/claude-3.7-sonnet',
      'openai/gpt-4.1',
      'openai/gpt-4.1-mini',
      'google/gemini-2.5-pro',
      'google/gemini-2.5-flash',
      'deepseek/deepseek-r1',
    ],
  },
  {
    id: 'ollama',
    name: '本地 Ollama',
    baseUrl: 'http://localhost:11434/v1',
    strong: 'qwen2.5-coder:32b',
    cheap: 'qwen2.5-coder:14b',
    flash: 'qwen2.5-coder:7b',
    models: ['qwen2.5-coder:32b', 'qwen2.5-coder:14b', 'qwen2.5-coder:7b', 'deepseek-r1:32b'],
  },
] as const

const ALL_FALLBACK_MODELS = Array.from(new Set(PRESETS.flatMap((p) => [...p.models])))
const CUSTOM_SENTINEL = '__custom__'

const isHttpMode = () => typeof window !== 'undefined' && window.location.protocol.startsWith('http')

function ModelPicker({
  label,
  value,
  onChange,
  options,
  allowEmpty,
}: {
  label: string
  value: string
  onChange: (next: string) => void
  options: string[]
  allowEmpty?: boolean
}) {
  const [customMode, setCustomMode] = useState(false)
  const merged = value && !options.includes(value) ? [value, ...options] : options

  if (customMode) {
    return (
      <label>
        <span className="flex items-center justify-between gap-2">
          <span>{label}</span>
          <button
            type="button"
            className="env-detect-btn"
            onClick={() => setCustomMode(false)}
          >
            ← 返回下拉选择
          </button>
        </span>
        <input
          type="text"
          value={value}
          onChange={(e) => onChange(e.target.value)}
          placeholder="输入自定义模型 ID"
          className="mono"
        />
      </label>
    )
  }

  return (
    <label>
      <span>{label}</span>
      <select
        value={value}
        onChange={(e) => {
          if (e.target.value === CUSTOM_SENTINEL) {
            setCustomMode(true)
          } else {
            onChange(e.target.value)
          }
        }}
        className="mono"
      >
        {allowEmpty && <option value="">（默认跟随轻量模型）</option>}
        {merged.map((m) => (
          <option key={m} value={m}>
            {m}
          </option>
        ))}
        <option value={CUSTOM_SENTINEL}>+ 自定义输入模型名...</option>
      </select>
    </label>
  )
}

export function EnvModal({
  close,
  onSaved,
}: {
  close: () => void
  onSaved?: () => void
}) {
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [fetchingModels, setFetchingModels] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [savedOk, setSavedOk] = useState(false)
  const [fetchedModels, setFetchedModels] = useState<string[]>([])
  const [fetchHint, setFetchHint] = useState<string | null>(null)
  const [fetchError, setFetchError] = useState<string | null>(null)
  const [separateCheap, setSeparateCheap] = useState(false)
  const [cheapBaseUrl, setCheapBaseUrl] = useState('')
  const [cheapApiMode, setCheapApiMode] = useState<'chat' | 'responses'>('chat')
  const [cheapApiKey, setCheapApiKey] = useState('')
  const [cheapKeyConfigured, setCheapKeyConfigured] = useState(false)
  const [fetchingCheapModels, setFetchingCheapModels] = useState(false)
  const [fetchedCheapModels, setFetchedCheapModels] = useState<string[]>([])
  const [cheapFetchHint, setCheapFetchHint] = useState<string | null>(null)
  const [cheapFetchError, setCheapFetchError] = useState<string | null>(null)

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
        setCheapBaseUrl(data.cheapBaseUrl || '')
        setCheapApiMode(data.cheapApiMode === 'responses' ? 'responses' : 'chat')
        setCheapKeyConfigured(Boolean(data.cheapKeyConfigured))
        setSeparateCheap(Boolean(data.cheapBaseUrl || data.cheapKeyConfigured))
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

  const matchedPreset = PRESETS.find(
    (p) => llmBaseUrl.trim().toLowerCase().startsWith(p.baseUrl.toLowerCase()),
  )
  const matchedCheapPreset = PRESETS.find(
    (p) => cheapBaseUrl.trim().toLowerCase().startsWith(p.baseUrl.toLowerCase()),
  )
  const modelOptions =
    fetchedModels.length > 0
      ? fetchedModels
      : matchedPreset
        ? [...matchedPreset.models]
        : ALL_FALLBACK_MODELS
  const cheapModelOptions =
    separateCheap
      ? fetchedCheapModels.length > 0
        ? fetchedCheapModels
        : matchedCheapPreset
          ? [...matchedCheapPreset.models]
          : ALL_FALLBACK_MODELS
      : modelOptions

  function applyPreset(p: (typeof PRESETS)[number]) {
    setLlmBaseUrl(p.baseUrl)
    setModelStrong(p.strong)
    if (!separateCheap) {
      setModelCheap(p.cheap)
      setModelFlash(p.flash)
    }
    setFetchedModels([])
    setFetchHint(null)
    setFetchError(null)
    setSavedOk(false)
  }

  function applyCheapPreset(p: (typeof PRESETS)[number]) {
    setCheapBaseUrl(p.baseUrl)
    setModelCheap(p.cheap)
    setFetchedCheapModels([])
    setCheapFetchHint(null)
    setCheapFetchError(null)
    setSavedOk(false)
  }

  async function handleFetchCheapModels() {
    setError(null)
    setCheapFetchHint(null)
    setCheapFetchError(null)
    if (!isHttpMode()) return
    setFetchingCheapModels(true)
    try {
      const res = await fetch('/api/env/models', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          llmBaseUrl: cheapBaseUrl,
          llmApiKey: cheapApiKey,
          bypassLlmProxy,
          keyScope: 'cheap',
        }),
      })
      const data = await res.json()
      if (!res.ok) {
        setCheapFetchError(data.error || '拉取弱模型列表失败')
        return
      }
      const list = Array.isArray(data.models) ? (data.models as string[]) : []
      if (list.length === 0) {
        setCheapFetchError('接口返回了 0 个模型（该服务商可能未开放 /models 列表，可用下方「自定义输入」手动填模型名）')
      } else {
        setFetchedCheapModels(list)
        setCheapFetchHint(`✓ 已从接口拉取 ${list.length} 个弱模型，可在下方下拉选择`)
        if (!modelCheap || !list.includes(modelCheap)) {
          setModelCheap(list[0])
        }
      }
    } catch (e) {
      setCheapFetchError(String(e))
    } finally {
      setFetchingCheapModels(false)
    }
  }

  async function handleFetchModels() {
    setError(null)
    setFetchHint(null)
    setFetchError(null)
    if (!isHttpMode()) return
    setFetchingModels(true)
    try {
      const res = await fetch('/api/env/models', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ llmBaseUrl, llmApiKey, bypassLlmProxy }),
      })
      const data = await res.json()
      if (!res.ok) {
        setFetchError(data.error || '拉取模型列表失败')
        return
      }
      const list = Array.isArray(data.models) ? (data.models as string[]) : []
      if (list.length === 0) {
        setFetchError('接口返回 0 个模型，已保留内置下拉列表')
      } else {
        setFetchedModels(list)
        setFetchHint(`✓ 已从接口拉取 ${list.length} 个可用模型，可直接下拉选择`)
        if (!modelStrong || !list.includes(modelStrong)) setModelStrong(list[0])
        if (!separateCheap && (!modelCheap || !list.includes(modelCheap))) setModelCheap(list[0])
      }
    } catch (e) {
      setFetchError(String(e))
    } finally {
      setFetchingModels(false)
    }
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
          cheapBaseUrl: separateCheap ? cheapBaseUrl : '',
          cheapApiMode: separateCheap ? cheapApiMode : '',
          cheapApiKey: separateCheap ? cheapApiKey : '',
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
        setCheapKeyConfigured(Boolean(data.env.cheapKeyConfigured))
        setGithubTokenConfigured(Boolean(data.env.githubTokenConfigured))
      }
      setLlmApiKey('')
      setCheapApiKey('')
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
                  <button
                    key={p.id}
                    type="button"
                    aria-pressed={matchedPreset?.id === p.id}
                    onClick={() => applyPreset(p)}
                  >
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
                <span className="flex items-center justify-between gap-2">
                  <span>接口地址（Base URL）</span>
                  <button
                    type="button"
                    className="env-detect-btn inline-flex items-center gap-1"
                    disabled={fetchingModels || !llmBaseUrl.trim()}
                    onClick={handleFetchModels}
                  >
                    <RefreshCw size={11} />
                    {fetchingModels ? '拉取中...' : '从接口拉取可用模型'}
                  </button>
                </span>
                <input
                  type="text"
                  value={llmBaseUrl}
                  onChange={(e) => setLlmBaseUrl(e.target.value)}
                  placeholder="https://api.openai.com/v1"
                  className="mono"
                />
              </label>

              {fetchHint && (
                <div className="text-[12px] text-[var(--positive)]">{fetchHint}</div>
              )}
              {fetchError && (
                <div className="run-error" style={{ margin: 0 }}>{fetchError}</div>
              )}

              <div className="run-two-col">
                <ModelPicker
                  label="强模型（Stage 3 强模型 / 审查）"
                  value={modelStrong}
                  onChange={setModelStrong}
                  options={modelOptions}
                />
                {!separateCheap ? (
                  <ModelPicker
                    label="弱模型（Stage 3 弱模型对照 / 初筛）"
                    value={modelCheap}
                    onChange={setModelCheap}
                    options={cheapModelOptions}
                  />
                ) : (
                  <ModelPicker
                    label="极速模型（可选 · 快速处理）"
                    value={modelFlash}
                    onChange={setModelFlash}
                    options={modelOptions}
                    allowEmpty
                  />
                )}
              </div>

              {!separateCheap ? (
                <button
                  type="button"
                  className="env-add-provider-btn inline-flex items-center justify-center gap-1.5"
                  onClick={() => setSeparateCheap(true)}
                >
                  <Plus size={14} />
                  弱模型用不同服务商？添加独立 API Key 与地址（如 GPT + 通义千问 / DeepSeek）
                </button>
              ) : (
                <div className="env-subcard">
                  <div className="flex items-center justify-between gap-2">
                    <span className="env-section-title" style={{ marginBottom: 0 }}>
                      弱模型独立服务商 / Key
                    </span>
                    <button
                      type="button"
                      className="env-detect-btn"
                      onClick={() => {
                        setSeparateCheap(false)
                        setCheapBaseUrl('')
                        setCheapApiKey('')
                        setCheapFetchError(null)
                        setCheapFetchHint(null)
                      }}
                    >
                      改回共用同一 Key
                    </button>
                  </div>
                  <div className="repo-preset-chips">
                    {PRESETS.map((p) => (
                      <button
                        key={p.id}
                        type="button"
                        aria-pressed={matchedCheapPreset?.id === p.id}
                        onClick={() => applyCheapPreset(p)}
                      >
                        {p.name}
                      </button>
                    ))}
                  </div>
                  <label>
                    <span>
                      弱模型 API Key{' '}
                      <b className={cheapKeyConfigured ? 'env-tag ok' : 'env-tag warn'}>
                        {cheapKeyConfigured ? '已配置' : '未配置'}
                      </b>
                    </span>
                    <input
                      type="password"
                      value={cheapApiKey}
                      onChange={(e) => setCheapApiKey(e.target.value)}
                      placeholder={
                        cheapKeyConfigured
                          ? '已保存（留空保持不变，输入可覆盖）'
                          : '粘贴弱模型服务商 Key（如 Qwen / DeepSeek）'
                      }
                      className="mono"
                      autoComplete="off"
                    />
                  </label>
                  <label>
                    <span className="flex items-center justify-between gap-2">
                      <span>弱模型接口地址（Base URL）</span>
                      <button
                        type="button"
                        className="env-detect-btn inline-flex items-center gap-1"
                        disabled={fetchingCheapModels || !cheapBaseUrl.trim()}
                        onClick={handleFetchCheapModels}
                      >
                        <RefreshCw size={11} />
                        {fetchingCheapModels ? '拉取中...' : '拉取弱模型列表'}
                      </button>
                    </span>
                    <input
                      type="text"
                      value={cheapBaseUrl}
                      onChange={(e) => setCheapBaseUrl(e.target.value)}
                      placeholder="例如 https://dashscope.aliyuncs.com/compatible-mode/v1"
                      className="mono"
                    />
                  </label>
                  {cheapFetchHint && (
                    <div className="text-[12px] text-[var(--positive)]">{cheapFetchHint}</div>
                  )}
                  {cheapFetchError && (
                    <div className="run-error" style={{ margin: 0 }}>{cheapFetchError}</div>
                  )}
                  <div className="run-two-col">
                    <ModelPicker
                      label="弱模型（Stage 3 弱模型对照 / 初筛）"
                      value={modelCheap}
                      onChange={setModelCheap}
                      options={cheapModelOptions}
                    />
                    <label>
                      <span>弱模型接口协议</span>
                      <select
                        value={cheapApiMode}
                        onChange={(e) => setCheapApiMode(e.target.value === 'responses' ? 'responses' : 'chat')}
                        className="mono"
                      >
                        <option value="chat">chat（OpenAI 兼容，通用）</option>
                        <option value="responses">responses（新版 Responses API）</option>
                      </select>
                    </label>
                  </div>
                </div>
              )}

              {!separateCheap && (
                <div className="run-two-col">
                  <ModelPicker
                    label="极速模型（可选 · 快速处理）"
                    value={modelFlash}
                    onChange={setModelFlash}
                    options={modelOptions}
                    allowEmpty
                  />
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
              )}
              {separateCheap && (
                <label>
                  <span>主网关接口协议（强模型）</span>
                  <select
                    value={llmApiMode}
                    onChange={(e) => setLlmApiMode(e.target.value === 'responses' ? 'responses' : 'chat')}
                    className="mono"
                  >
                    <option value="chat">chat（OpenAI 兼容，通用）</option>
                    <option value="responses">responses（新版 Responses API）</option>
                  </select>
                </label>
              )}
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
