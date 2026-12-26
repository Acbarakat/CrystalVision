-- Ezel (4-053R): When your opponent casts a Summon, activate all the Forwards
-- you control.
return {
    on_summon_cast = function(ctx)
        if ctx:event_player() == ctx.controller then return end
        for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "mine" })) do
            forward:activate()
        end
    end,
}
