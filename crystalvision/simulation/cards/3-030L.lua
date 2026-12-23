-- Kuja (3-030L): When Kuja attacks, choose 1 Forward. You may pay 《1》. If
-- you do so, dull it.
-- When Kuja attacks, choose 1 Forward. You may pay 《氷》. If you do so,
-- Freeze it.
return {
    on_attack = function(ctx)
        local target = ctx:choose_target({ kind = "Forward" })
        if target and ctx:may_pay({ "any" }) then target:dull() end
    end,
    on_attack_2 = function(ctx)
        local target = ctx:choose_target({ kind = "Forward" })
        if target and ctx:may_pay({ "Ice" }) then target:freeze() end
    end,
}
