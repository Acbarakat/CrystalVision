-- Zell: When Zell attacks, choose 1 Forward of cost 3 or less opponent
-- controls. It cannot block this turn.
return {
    on_attack = function(ctx)
        local target = ctx:choose_target({
            kind = "Forward", scope = "opponent", max_cost = 3,
        })
        if target then target:grant_keyword("Cannot Block") end
    end,
}
