-- Ingus: When Ingus enters the field, you may play 1 [Job (Standard Unit)] of
-- cost 2 or less from your hand onto the field.
return {
    on_enter = function(ctx)
        ctx:play_from_hand({ job = "Standard Unit", max_cost = 2, optional = true })
    end,
}
