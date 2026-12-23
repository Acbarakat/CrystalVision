-- Quistis: When Quistis enters the field, you may play 1 Water Forward of
-- cost 3 or less from your hand onto the field. The Forwards of cost 2 or
-- less you control gain +1000 power.
return {
    on_enter = function(ctx)
        ctx:play_from_hand({ kind = "Forward", element = "Water", max_cost = 3, optional = true })
    end,
    power_grants = { { amount = 1000, max_cost = 2 } },
}
