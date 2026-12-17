import { useEffect, useState } from 'react'
import { CheckCircle2, KeyRound, Plus, RefreshCw, Save, ShieldCheck, Trash2, X } from 'lucide-react'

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
  hint,
  sourceTag,
  value,
  onChange,
  options,
  allowEmpty,
}: {
  label: string
  hint: string
  sourceTag: string
  value: string
  onChange: (next: string) => void
  options: string[]
  allowEmpty?: boolean
}) {
  const [customMode, setCustomMode] = useState(false)
  const merged = value && !options.includes(value) ? [value, ...options] : options

  return (
    <div className="env-role-row">
      <div className="env-role-meta">
        <div className="flex items-center gap-2">
          <strong>{label}</strong>
          <span className="env-source-pill">{sourceTag}</span>
        </div>
        <span className="text-[11.5px] text-[var(--muted)]">{hint}</span>
      </div>
      <div className="env-role-control">
        {customMode ? (
          <div className="flex items-center gap-1.5">
            <input
              type="text"
              value={value}
              onChange={(e) => onChange(e.target.value)}
              placeholder="输入自定义模型 ID"
              className="mono"
              style={{ flex: 1 }}
            />
            <button type="button" className="env-detect-btn" onClick={() => setCustomMode(false)}>
              下拉
            </button>
          </div>
        ) : (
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
            {allowEmpty && <option value="">（留空则跟随弱模型）</option>}
            {merged.map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
            <option value={CUSTOM_SENTINEL}>+ 自定义输入模型名...</option>
          </select>
        )}
      </div>
    </div>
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
  const [error, setError] = useState<string | null>(null)
  const [savedOk, setSavedOk] = useState(false)

  // Provider 1 (Primary / Strong)
  const [llmBaseUrl, setLlmBaseUrl] = useState('')
  const [llmApiMode, setLlmApiMode] = useState<'chat' | 'responses'>('chat')
  const [llmApiKey, setLlmApiKey] = useState('')
  const [llmKeyConfigured, setLlmKeyConfigured] = useState(false)
  const [fetchingP1, setFetchingP1] = useState(false)
  const [p1Models, setP1Models] = useState<string[]>([])
  const [p1Hint, setP1Hint] = useState<string | null>(null)
  const [p1Error, setP1Error] = useState<string | null>(null)

  // Provider 2 (Optional / Weak + Flash)
  const [hasProvider2, setHasProvider2] = useState(false)
  const [cheapBaseUrl, setCheapBaseUrl] = useState('')
  const [cheapApiMode, setCheapApiMode] = useState<'chat' | 'responses'>('chat')
  const [cheapApiKey, setCheapApiKey] = useState('')
  const [cheapKeyConfigured, setCheapKeyConfigured] = useState(false)
  const [fetchingP2, setFetchingP2] = useState(false)
  const [p2Models, setP2Models] = useState<string[]>([])
  const [p2Hint, setP2Hint] = useState<string | null>(null)
  const [p2Error, setP2Error] = useState<string | null>(null)

  // Role assignments
  const [modelStrong, setModelStrong] = useState('')
  const [modelCheap, setModelCheap] = useState('')
  const [modelFlash, setModelFlash] = useState('')

  // GitHub & proxy
  const [githubToken, setGithubToken] = useState('')
  const [githubTokenConfigured, setGithubTokenConfigured] = useState(false)
  const [githubProxy, setGithubProxy] = useState('')
  const [bypassLlmProxy, setBypassLlmProxy] = useState(false)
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
        setHasProvider2(Boolean(data.cheapBaseUrl || data.cheapKeyConfigured))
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

  const matchedP1 = PRESETS.find((p) => llmBaseUrl.trim().toLowerCase().startsWith(p.baseUrl.toLowerCase()))
  const matchedP2 = PRESETS.find((p) => cheapBaseUrl.trim().toLowerCase().startsWith(p.baseUrl.toLowerCase()))

  const p1Options = p1Models.length > 0 ? p1Models : matchedP1 ? [...matchedP1.models] : ALL_FALLBACK_MODELS
  const p2Options = hasProvider2
    ? p2Models.length > 0
      ? p2Models
      : matchedP2
        ? [...matchedP2.models]
        : ALL_FALLBACK_MODELS
    : p1Options

  function applyP1Preset(p: (typeof PRESETS)[number]) {
    setLlmBaseUrl(p.baseUrl)
    setModelStrong(p.strong)
    if (!hasProvider2) {
      setModelCheap(p.cheap)
      setModelFlash(p.flash)
    }
    setP1Models([])
    setP1Hint(null)
    setP1Error(null)
    setSavedOk(false)
  }

  function applyP2Preset(p: (typeof PRESETS)[number]) {
    setCheapBaseUrl(p.baseUrl)
    setModelCheap(p.cheap)
    setModelFlash(p.flash)
    setP2Models([])
    setP2Hint(null)
    setP2Error(null)
    setSavedOk(false)
  }

  async function fetchModelsFor(which: 'p1' | 'p2') {
    if (!isHttpMode()) return
    const isP2 = which === 'p2'
    if (isP2) {
      setFetchingP2(true)
      setP2Hint(null)
      setP2Error(null)
    } else {
      setFetchingP1(true)
      setP1Hint(null)
      setP1Error(null)
    }
    try {
      const res = await fetch('/api/env/models', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          llmBaseUrl: isP2 ? cheapBaseUrl : llmBaseUrl,
          llmApiKey: isP2 ? cheapApiKey : llmApiKey,
          bypassLlmProxy,
          keyScope: isP2 ? 'cheap' : 'strong',
        }),
      })
      const data = await res.json()
      if (!res.ok) {
        const msg = data.error || '拉取模型列表失败'
        if (isP2) setP2Error(msg)
        else setP1Error(msg)
        return
      }
      const list = Array.isArray(data.models) ? (data.models as string[]) : []
      if (list.length === 0) {
        const msg = '接口返回 0 个模型（可能未开放 /models 列表，可用下拉里的「自定义输入」）'
        if (isP2) setP2Error(msg)
        else setP1Error(msg)
        return
      }
      if (isP2) {
        setP2Models(list)
        setP2Hint(`✓ 已拉取 ${list.length} 个模型，已更新下方弱/极速模型下拉列表`)
        if (!modelCheap || !list.includes(modelCheap)) setModelCheap(list[0])
      } else {
        setP1Models(list)
        setP1Hint(`✓ 已拉取 ${list.length} 个模型，已更新下方模型下拉列表`)
        if (!modelStrong || !list.includes(modelStrong)) setModelStrong(list[0])
        if (!hasProvider2 && (!modelCheap || !list.includes(modelCheap))) setModelCheap(list[0])
      }
    } catch (e) {
      if (isP2) setP2Error(String(e))
      else setP1Error(String(e))
    } finally {
      if (isP2) setFetchingP2(false)
      else setFetchingP1(false)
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
          cheapBaseUrl: hasProvider2 ? cheapBaseUrl : '',
          cheapApiMode: hasProvider2 ? cheapApiMode : '',
          cheapApiKey: hasProvider2 ? cheapApiKey : '',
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
            {/* Step 1: Providers */}
            <div className="env-section">
              <div className="env-section-title">1. 配置模型服务商</div>

              {/* Provider 1 Card */}
              <div className="env-provider-card">
                <div className="flex items-center justify-between gap-2">
                  <strong className="text-[13px]">模型服务商 1（主网关）</strong>
                  <b className={llmKeyConfigured ? 'env-tag ok' : 'env-tag warn'}>
                    {llmKeyConfigured ? 'Key 已配置' : 'Key 未配置'}
                  </b>
                </div>
                <div className="repo-preset-chips">
                  {PRESETS.map((p) => (
                    <button
                      key={p.id}
                      type="button"
                      aria-pressed={matchedP1?.id === p.id}
                      onClick={() => applyP1Preset(p)}
                    >
                      {p.name}
                    </button>
                  ))}
                </div>
                <div className="env-grid">
                  <label>
                    <span>API Key</span>
                    <input
                      type="password"
                      value={llmApiKey}
                      onChange={(e) => setLlmApiKey(e.target.value)}
                      placeholder={llmKeyConfigured ? '已保存（留空保持不变，输入可覆盖）' : '粘贴 sk-... 密钥'}
                      className="mono"
                      autoComplete="off"
                    />
                  </label>
                  <div className="run-two-col">
                    <label>
                      <span className="flex items-center justify-between gap-1">
                        <span>接口地址（Base URL）</span>
                        <button
                          type="button"
                          className="env-detect-btn inline-flex items-center gap-1"
                          disabled={fetchingP1 || !llmBaseUrl.trim()}
                          onClick={() => fetchModelsFor('p1')}
                        >
                          <RefreshCw size={11} />
                          {fetchingP1 ? '拉取中...' : '拉取模型'}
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
                    <label>
                      <span>接口协议</span>
                      <select
                        value={llmApiMode}
                        onChange={(e) => setLlmApiMode(e.target.value === 'responses' ? 'responses' : 'chat')}
                        className="mono"
                      >
                        <option value="chat">chat（通用）</option>
                        <option value="responses">responses（新版）</option>
                      </select>
                    </label>
                  </div>
                  {p1Hint && <div className="text-[12px] text-[var(--positive)]">{p1Hint}</div>}
                  {p1Error && <div className="run-error" style={{ margin: 0 }}>{p1Error}</div>}
                </div>
              </div>

              {/* Provider 2 Card or + Button */}
              {!hasProvider2 ? (
                <button
                  type="button"
                  className="env-add-provider-btn inline-flex items-center justify-center gap-1.5"
                  style={{ marginTop: 10 }}
                  onClick={() => setHasProvider2(true)}
                >
                  <Plus size={14} />
                  添加模型服务商 2（如强模型用 GPT、弱模型用 Qwen / DeepSeek）
                </button>
              ) : (
                <div className="env-subcard" style={{ marginTop: 10 }}>
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <strong className="text-[13px]">模型服务商 2（弱模型 / 跑腿模型）</strong>
                      <b className={cheapKeyConfigured ? 'env-tag ok' : 'env-tag warn'}>
                        {cheapKeyConfigured ? 'Key 已配置' : 'Key 未配置'}
                      </b>
                    </div>
                    <button
                      type="button"
                      className="env-detect-btn inline-flex items-center gap-1"
                      onClick={() => {
                        setHasProvider2(false)
                        setCheapBaseUrl('')
                        setCheapApiKey('')
                        setP2Models([])
                        setP2Hint(null)
                        setP2Error(null)
                      }}
                    >
                      <Trash2 size={11} />
                      移除
                    </button>
                  </div>
                  <div className="repo-preset-chips">
                    {PRESETS.map((p) => (
                      <button
                        key={p.id}
                        type="button"
                        aria-pressed={matchedP2?.id === p.id}
                        onClick={() => applyP2Preset(p)}
                      >
                        {p.name}
                      </button>
                    ))}
                  </div>
                  <div className="env-grid">
                    <label>
                      <span>API Key</span>
                      <input
                        type="password"
                        value={cheapApiKey}
                        onChange={(e) => setCheapApiKey(e.target.value)}
                        placeholder={cheapKeyConfigured ? '已保存（留空保持不变，输入可覆盖）' : '粘贴服务商 2 的 Key'}
                        className="mono"
                        autoComplete="off"
                      />
                    </label>
                    <div className="run-two-col">
                      <label>
                        <span className="flex items-center justify-between gap-1">
                          <span>接口地址（Base URL）</span>
                          <button
                            type="button"
                            className="env-detect-btn inline-flex items-center gap-1"
                            disabled={fetchingP2 || !cheapBaseUrl.trim()}
                            onClick={() => fetchModelsFor('p2')}
                          >
                            <RefreshCw size={11} />
                            {fetchingP2 ? '拉取中...' : '拉取模型'}
                          </button>
                        </span>
                        <input
                          type="text"
                          value={cheapBaseUrl}
                          onChange={(e) => setCheapBaseUrl(e.target.value)}
                          placeholder="https://dashscope.aliyuncs.com/compatible-mode/v1"
                          className="mono"
                        />
                      </label>
                      <label>
                        <span>接口协议</span>
                        <select
                          value={cheapApiMode}
                          onChange={(e) => setCheapApiMode(e.target.value === 'responses' ? 'responses' : 'chat')}
                          className="mono"
                        >
                          <option value="chat">chat（通用）</option>
                          <option value="responses">responses（新版）</option>
                        </select>
                      </label>
                    </div>
                    {p2Hint && <div className="text-[12px] text-[var(--positive)]">{p2Hint}</div>}
                    {p2Error && <div className="run-error" style={{ margin: 0 }}>{p2Error}</div>}
                  </div>
                </div>
              )}
            </div>

            <div className="env-divider" />

            {/* Step 2: Role assignment (Strong / Weak / Flash) */}
            <div className="env-section">
              <div className="env-section-title">2. 分配角色（强 / 弱 / 极速）</div>
              <div className="env-role-list">
                <ModelPicker
                  label="强模型"
                  hint="Stage 3 强模型解题、Stage 4 审查与核心出题"
                  sourceTag="走服务商 1"
                  value={modelStrong}
                  onChange={setModelStrong}
                  options={p1Options}
                />
                <ModelPicker
                  label="弱模型"
                  hint="Stage 3 弱模型对照（拉分差）、常规初筛"
                  sourceTag={hasProvider2 ? '走服务商 2' : '走服务商 1'}
                  value={modelCheap}
                  onChange={setModelCheap}
                  options={p2Options}
                />
                <ModelPicker
                  label="极速模型（可选）"
                  hint="跑腿省钱用：预检、词干提取、简单回归测试"
                  sourceTag={hasProvider2 ? '走服务商 2' : '走服务商 1'}
                  value={modelFlash}
                  onChange={setModelFlash}
                  options={p2Options}
                  allowEmpty
                />
              </div>
            </div>

            <div className="env-divider" />

            {/* Step 3: GitHub & Proxy */}
            <div className="env-grid">
              <div className="env-section-title">3. GitHub 与网络代理</div>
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
