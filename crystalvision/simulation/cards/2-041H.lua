-- Doctor Cid: When a Backup you control is broken by your opponent's Summon
-- or ability, your opponent puts 1 Character from his field into the Break
-- Zone (he selects it; it is put there, not broken).
return {
    global_leave = true,
    on_leave_field = function(ctx)
        if ctx:leave_zone() ~= "break_zone" then return end
        if not (ctx:left_was_backup() and ctx:left_broken()) then return end
        if ctx:event_player() ~= ctx.controller then return end
        if ctx:left_cause_kind() == nil then return end
        if ctx:left_cause_controller() == ctx.controller then return end
        local character = ctx:select_permanent({ kind = "Character" }, "opponent")
        if character then character:put_in_break_zone() end
    end,
}
