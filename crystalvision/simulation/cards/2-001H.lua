-- Irvine (Backup): When Irvine enters the field, choose 1 Forward. Deal it
-- 6000 damage.
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward" })
        if target then target:deal_damage(6000) end
    end,
}
