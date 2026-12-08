-- Scholar: dull and put Scholar in Break Zone; return your Forward to hand.
return { activated = { dull_source = true, discard_source = true,
    on_resolve = function(ctx) local target = ctx:choose_forward_filtered("mine"); if target then target:return_to_hand() end end } }
