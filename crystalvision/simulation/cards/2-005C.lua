-- Sage (Backup): When Sage enters the field, choose 1 Forward. It gains Haste
-- until the end of the turn.
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward" })
        if target then target:grant_keyword("Haste") end
    end,
}
