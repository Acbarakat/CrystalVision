-- Gadot: (1) you may play 1 Fire Forward of cost 2 or less from your hand onto
-- the field. (2) All Forwards you control gain +1000 power until end of turn.
-- Clauses resolve in printed order, so a Forward played by (1) is boosted by (2).
return {
    on_enter = function(ctx)
        if ctx:can_play_from_hand("Forward", "Fire", 2) and ctx:may() then
            ctx:play_from_hand("Forward", "Fire", 2)
        end
        for _, forward in ipairs(ctx:forwards("mine")) do
            forward:gain_power(1000)
        end
    end,
}
