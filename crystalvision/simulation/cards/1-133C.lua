-- Sage: return a Character card from your Break Zone to your hand.
return { on_enter = function(ctx) ctx:return_card_from_break_zone("Character") end }
