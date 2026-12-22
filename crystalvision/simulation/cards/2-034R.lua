-- Zargabaath: When Zargabaath enters the field, you may play a Forward of any
-- Element except Ice and of cost 3 or less from your hand onto the field.
return {
    on_enter = function(ctx)
        ctx:play_from_hand({ kind = "Forward", exclude_element = "Ice", max_cost = 3, optional = true })
    end,
}
