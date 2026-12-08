-- Lenne: activate when the opponent casts a Summon.
return {
    on_summon_cast = function(ctx)
        if ctx:event_player() == ctx.controller then return end
        local source = ctx:source()
        if source then source:activate() end
    end,
}
