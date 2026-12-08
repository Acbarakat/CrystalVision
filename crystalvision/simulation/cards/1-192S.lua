-- Cid Raines: damage a dull Forward; if it breaks this turn the opponent discards.
return {
    on_enter = function(ctx)
        local target = ctx:choose_forward_filtered("opponent", nil, "dull")
        if target then
            target:deal_damage(4000)
            ctx:mark_delayed_break(target)
        end
    end,
    on_delayed_break = function(ctx)
        ctx:discard_opponent_card()
    end,
}
