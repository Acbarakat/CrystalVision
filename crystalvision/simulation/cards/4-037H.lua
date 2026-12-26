-- Serah (4-037H): When Serah enters the field, choose 1 Forward opponent
-- controls. If you control a [Category (XIII)] Forward other than Serah, dull
-- it and Freeze it.
-- When Serah attacks, you may pay 《氷》《氷》, if you do so, your opponent
-- discards 1 card from his/her hand.
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        if target and ctx:condition({ kind = "Forward", scope = "mine", category = "XIII", exclude_self = true, min = 1 }) then
            target:dull()
            target:freeze()
        end
    end,
    on_attack = function(ctx)
        if ctx:may_pay({ "Ice", "Ice" }) then ctx:discard_from_hand("opponent", 1) end
    end,
}
