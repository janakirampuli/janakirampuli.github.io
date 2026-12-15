require "jekyll"
require "jekyll/commands/serve/servlet"
require "net/http"

# The public feed only allows browser requests from the deployed site.
module HealthPreview
  FEED = URI("https://health.janakirampuli.workers.dev/public/daily.json")

  def do_GET(request, response)
    return super unless request.path == "/health/daily.json"

    upstream = Net::HTTP.start(FEED.host, FEED.port, use_ssl: true, open_timeout: 5, read_timeout: 10) do |http|
      http.get(FEED.request_uri)
    end
    response["Content-Type"] = "application/json"
    response["Cache-Control"] = "no-store"
    response.status = upstream.code.to_i
    response.body = upstream.body
  rescue Timeout::Error, SocketError, SystemCallError, OpenSSL::SSL::SSLError
    response.status = 502
  end
end

Jekyll::Commands::Serve::Servlet.prepend(HealthPreview)
ARGV.unshift("serve", "--livereload")
load Gem.bin_path("jekyll", "jekyll")
