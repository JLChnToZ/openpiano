export interface PictureInPictureOptions {
  canvas: HTMLCanvasElement
  onChange: (active: boolean) => void
  onPlay?: () => void
  onPause?: () => void
  onVolumeChange?: (volume: number, muted: boolean) => void
  onError?: (message: string) => void
}

/** Manages standard Video Picture-in-Picture backed by `canvas.captureStream`. */
export class PictureInPictureController {
  readonly supported: boolean
  private readonly canvas: HTMLCanvasElement
  private readonly onChange: (active: boolean) => void
  private readonly onPlay: (() => void) | undefined
  private readonly onPause: (() => void) | undefined
  private readonly onVolumeChange: ((volume: number, muted: boolean) => void) | undefined
  private readonly onError: ((message: string) => void) | undefined
  private video: HTMLVideoElement | undefined
  private stream: MediaStream | undefined
  private isActive = false
  private isAutoEntered = false
  private syncing = false
  private exiting = false
  private desiredVolume = 0.85
  private desiredMuted = false

  constructor(options: PictureInPictureOptions) {
    this.canvas = options.canvas
    this.onChange = options.onChange
    this.onPlay = options.onPlay
    this.onPause = options.onPause
    this.onVolumeChange = options.onVolumeChange
    this.onError = options.onError
    this.supported =
      typeof document !== 'undefined' &&
      'pictureInPictureEnabled' in document &&
      document.pictureInPictureEnabled &&
      typeof this.canvas.captureStream === 'function'
  }

  get active(): boolean {
    return this.isActive
  }

  get autoEntered(): boolean {
    return this.isAutoEntered
  }

  /** Mirror volume/mute state onto the hidden video so the PiP mute button stays in sync. */
  syncVolume(volume: number): void {
    const clamped = Math.max(0, Math.min(1, volume))
    this.desiredVolume = clamped
    this.desiredMuted = clamped === 0
    if (!this.supported || !this.video) return
    this.syncing = true
    try {
      this.video.muted = this.desiredMuted
      if (clamped > 0) this.video.volume = clamped
    } finally {
      this.syncing = false
    }
  }

  /** Mirror playback state onto the hidden muted video so PiP controls and Auto-PiP stay in sync. */
  syncPlayback(playing: boolean): void {
    if (!this.supported) return
    if (playing) {
      const video = this.ensureVideo()
      if (video.paused) {
        this.syncing = true
        void video
          .play()
          .catch(() => {
            if (!video.muted) {
              video.muted = true
              return video.play().catch(() => {})
            }
          })
          .finally(() => {
            this.syncing = false
          })
      }
    } else if (this.video && !this.video.paused) {
      this.syncing = true
      try {
        this.video.pause()
      } finally {
        this.syncing = false
      }
    }
  }

  async enter(auto = false): Promise<boolean> {
    if (!this.supported || this.isActive) return false
    const video = this.ensureVideo()
    try {
      await this.ensureReady(video)
      await video.requestPictureInPicture()
      this.isAutoEntered = auto
      return true
    } catch (err) {
      if (!auto) {
        this.onError?.(
          err instanceof Error && err.name === 'NotAllowedError'
            ? 'Picture in picture was blocked by this browser.'
            : 'Could not open picture in picture.',
        )
      }
      return false
    }
  }

  async exit(): Promise<void> {
    this.isAutoEntered = false
    if (!this.video || document.pictureInPictureElement !== this.video) return
    this.exiting = true
    try {
      await document.exitPictureInPicture()
    } catch {
      // Ignore errors when the PiP window is already closing.
    } finally {
      this.exiting = false
    }
  }

  async toggle(): Promise<void> {
    if (this.isActive) await this.exit()
    else await this.enter(false)
  }

  private ensureVideo(): HTMLVideoElement {
    if (this.video) {
      if (!this.stream || this.stream.getVideoTracks().every((t) => t.readyState === 'ended')) {
        this.stream = this.canvas.captureStream(30)
        this.video.srcObject = this.stream
      }
      return this.video
    }

    const video = document.createElement('video')
    video.className = 'pip-video'
    video.muted = this.desiredMuted
    video.volume = this.desiredVolume > 0 ? this.desiredVolume : 1
    video.playsInline = true
    video.disableRemotePlayback = true
    video.setAttribute('aria-hidden', 'true')
    video.tabIndex = -1

    video.addEventListener('enterpictureinpicture', () => {
      this.isActive = true
      this.onChange(true)
    })
    video.addEventListener('leavepictureinpicture', () => {
      this.isActive = false
      this.isAutoEntered = false
      this.onChange(false)
    })
    video.addEventListener('play', () => {
      if (!this.syncing && !this.exiting && this.isActive) this.onPlay?.()
    })
    video.addEventListener('pause', () => {
      if (!this.syncing && !this.exiting && this.isActive) this.onPause?.()
    })
    video.addEventListener('volumechange', () => {
      if (!this.syncing && !this.exiting && this.isActive) {
        this.onVolumeChange?.(video.volume, video.muted)
      }
    })

    this.stream = this.canvas.captureStream(30)
    video.srcObject = this.stream
    document.body.append(video)
    this.video = video
    return video
  }

  private async ensureReady(video: HTMLVideoElement): Promise<void> {
    if (video.paused) {
      this.syncing = true
      try {
        await video.play().catch(() => {
          if (!video.muted) {
            video.muted = true
            return video.play().catch(() => {})
          }
        })
      } finally {
        this.syncing = false
      }
    }
    if (video.readyState >= HTMLMediaElement.HAVE_METADATA) return
    await new Promise<void>((resolve, reject) => {
      const timeout = window.setTimeout(() => {
        cleanup()
        reject(new Error('Video metadata timed out.'))
      }, 2000)
      const onReady = () => {
        cleanup()
        resolve()
      }
      const onError = () => {
        cleanup()
        reject(new Error('Video stream failed to load.'))
      }
      const cleanup = () => {
        clearTimeout(timeout)
        video.removeEventListener('loadedmetadata', onReady)
        video.removeEventListener('error', onError)
      }
      video.addEventListener('loadedmetadata', onReady, { once: true })
      video.addEventListener('error', onError, { once: true })
    })
  }
}
